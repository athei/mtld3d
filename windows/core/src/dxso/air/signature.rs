//! The arguments and outputs of an entry function.
//!
//! Each one has a type, the attributes of its parameter and a metadata node
//! that binds it to a vertex attribute, a varying, a slot or a raster input.
//! The nodes are mostly constant, so their operands are packed at compile
//! time and `module` adds what varies: the argument's index, a slot or a name.

use mtld3d_shared::mtl::{
    PS_ALPHA_REF_SLOT, PS_BOOL_CONST_SLOT, PS_BUMP_ENV_SLOT, PS_DRAW_SLOT, PS_FLOAT_CONST_SLOT,
    PS_FOG_SLOT, PS_INT_CONST_SLOT, PS_LOD_BIAS_SLOT, PS_SUBTEXEL_SLOT, VS_BOOL_CONST_SLOT,
    VS_CONST_ROWS_SLOT, VS_DRAW_SLOT, VS_FLOAT_CONST_SLOT, VS_INT_CONST_SLOT, VS_LOD_SLOT,
    VS_POS_FIXUP_SLOT,
};

use super::{
    super::{ir::DeclUsage, link::Semantic},
    bits::{BitWriter, Packed, count},
    template::{
        POS_FIXUP_LAYOUT, PS_DRAW_LAYOUT, Tag, Text, Ty, VS_DRAW_LAYOUT, metadata_id, node_operand,
    },
};

/// Buffers an entry function can take.
const BUFFER_COUNT: usize = 16;

/// The shader stage a module is for.
#[derive(Debug, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Pixel,
}

/// A constant buffer argument, in the order of the MSL signatures.
// Copy: a one-byte table index passed by value.
#[derive(Clone, Copy)]
#[repr(u8)]
pub enum Buffer {
    /// `float4` rows of the vertex constant file.
    VsFloat,
    /// The half-pixel, depth clamp, scale and depth bias fixup of the position.
    PosFixup,
    /// Point size, inverse view and clip planes.
    VsDraw,
    /// `int4` rows of the vertex integer constants.
    VsInt,
    /// The vertex boolean constants, one bit each.
    VsBool,
    /// How many rows of the vertex constant file are bound, at least one.
    VsRows,
    /// Minimum and bias of the level of detail per vertex sampler.
    VsLod,
    /// `float4` rows of the pixel constant file.
    PsFloat,
    /// The alpha test's reference value.
    AlphaRef,
    /// Fog colour and parameters.
    Fog,
    /// Bump environment matrices and luminance.
    BumpEnv,
    /// Level of detail bias per sampler.
    LodBias,
    /// Texel offset per sampler for point sampling.
    Subtexel,
    /// Scale from render to logical pixels.
    PsDraw,
    /// `int4` rows of the pixel integer constants.
    PsInt,
    /// The pixel boolean constants, one bit each.
    PsBool,
}

/// The kind of texture an argument binds.
// Copy: a one-byte tag passed by value.
#[derive(Clone, Copy)]
pub enum TextureKind {
    Color2d,
    Cube,
    Volume,
    Depth2d,
}

/// One argument of an entry function.
// Copy: four bytes read out of the argument list by value.
#[derive(Clone, Copy)]
pub enum Argument {
    /// Vertex attribute `n`, a `float4`.
    Attribute(u8),
    /// The fragment position, a `float4`.
    Position,
    /// A `float4` varying interpolated to the centre of the pixel.
    Varying(Semantic),
    /// A `float4` varying the body interpolates to the places it asks for, an address.
    PulledVarying(Semantic),
    /// A `float4` varying taken from the provoking vertex.
    FlatVarying(Semantic),
    /// The depth fog reads, a `float` without perspective.
    FogZ,
    /// The position within a point sprite, a `float2`.
    PointCoord,
    /// Whether the fragment is front facing, an `i1`.
    FrontFacing,
    /// The samples of the pixel the primitive covers, one bit each, an `i32`.
    CoveredSamples,
    /// The number of the vertex, an unsigned `i32`.
    VertexNumber,
    /// A constant buffer, a pointer.
    Buffer(Buffer),
    /// The texture at a slot.
    Texture(TextureKind, u8),
    /// The sampler at a slot.
    Sampler(u8),
}

/// One output of an entry function.
// Copy: three bytes read out of the output list by value.
#[derive(Clone, Copy)]
pub enum Output {
    /// The clip position, a `float4` kept invariant across pipelines.
    Position,
    /// A `float4` varying.
    Varying(Semantic),
    /// The depth fog reads, a `float`.
    FogZ,
    /// The point size, a `float`.
    PointSize,
    /// The clip distances, an array of `float`.
    ClipDistances,
    /// The colour of a render target, a `float4`.
    Color(u8),
    /// The fragment depth, a `float`.
    Depth,
    /// The sample mask, an `i32`.
    SampleMask,
}

/// The attributes of an argument's parameter.
pub enum Parameter {
    /// None.
    Plain,
    /// A buffer of unknown length.
    Pointer,
    /// A buffer of one known value: its alignment and its size.
    Reference(u32, u32),
    /// A sampler.
    Sampler,
}

/// The operand of a node that varies between shaders.
pub enum Middle {
    /// None: the node is constant.
    None,
    /// A slot, location or count.
    Int(u32),
    /// The name of a varying.
    Name(Semantic),
}

/// The operands of a node after the argument index: fixed, one that varies, fixed.
pub struct Node {
    pub before: &'static Tags,
    pub middle: Middle,
    pub after: &'static Tags,
}

/// Node operands packed at compile time.
pub struct Tags {
    chunks: [Packed; Self::CHUNKS],
    count: u32,
}

impl Tags {
    /// Pushes a packed run takes; the longest node needs all of them.
    const CHUNKS: usize = 4;

    const fn new(tags: &[Tag]) -> Self {
        let mut chunks = [const { Packed::new(0, 0) }; Self::CHUNKS];
        let mut chunk = 0;
        let mut at = 0;
        while at < tags.len() {
            let operand = node_operand(metadata_id(&tags[at]));
            if !chunks[chunk].has_room_for(&operand) {
                chunk += 1;
            }
            chunks[chunk] = chunks[chunk].then(&operand);
            at += 1;
        }
        Self {
            chunks,
            count: count(tags.len()),
        }
    }

    /// Number of operands.
    #[must_use]
    pub const fn count(&self) -> u32 {
        self.count
    }

    /// Append the operands to an open node record.
    pub fn write(&self, writer: &mut BitWriter<'_>) {
        for chunk in &self.chunks {
            writer.push_packed(chunk);
        }
    }
}

/// What the tables below hold for a constant buffer.
struct BufferInfo {
    ty: Ty,
    align: u32,
    size: u32,
    is_reference: bool,
    node: Tags,
}

impl BufferInfo {
    /// A buffer of `size`-byte elements without a known length.
    const fn pointer(ty: Ty, slot: u32, size: u32, name: Text) -> Self {
        Self {
            ty,
            align: size,
            size,
            is_reference: false,
            node: Tags::new(&[
                Tag::Text(Text::Buffer),
                Tag::Text(Text::LocationIndex),
                Tag::Int(slot),
                Tag::Int(1),
                Tag::Text(Text::Read),
                Tag::Text(Text::AddressSpace),
                Tag::Int(2),
                Tag::Text(Text::ArgTypeSize),
                Tag::Int(size),
                Tag::Text(Text::ArgTypeAlignSize),
                Tag::Int(size),
                Tag::Text(Text::ArgTypeName),
                Tag::Text(name),
            ]),
        }
    }

    /// A buffer of one four-byte scalar.
    const fn scalar(ty: Ty, slot: u32, name: Text) -> Self {
        Self {
            ty,
            align: 4,
            size: 4,
            is_reference: true,
            node: Tags::new(&[
                Tag::Text(Text::Buffer),
                Tag::Text(Text::BufferSize),
                Tag::Int(4),
                Tag::Text(Text::LocationIndex),
                Tag::Int(slot),
                Tag::Int(1),
                Tag::Text(Text::Read),
                Tag::Text(Text::AddressSpace),
                Tag::Int(2),
                Tag::Text(Text::ArgTypeSize),
                Tag::Int(4),
                Tag::Text(Text::ArgTypeAlignSize),
                Tag::Int(4),
                Tag::Text(Text::ArgTypeName),
                Tag::Text(name),
            ]),
        }
    }

    /// A buffer of one struct, whose layout is a fixed node.
    const fn layout(ty: Ty, slot: u32, (size, align): (u32, u32), layout: u32, name: Text) -> Self {
        Self {
            ty,
            align,
            size,
            is_reference: true,
            node: Tags::new(&[
                Tag::Text(Text::Buffer),
                Tag::Text(Text::BufferSize),
                Tag::Int(size),
                Tag::Text(Text::LocationIndex),
                Tag::Int(slot),
                Tag::Int(1),
                Tag::Text(Text::Read),
                Tag::Text(Text::AddressSpace),
                Tag::Int(2),
                Tag::Text(Text::StructTypeInfo),
                Tag::Node(layout),
                Tag::Text(Text::ArgTypeSize),
                Tag::Int(size),
                Tag::Text(Text::ArgTypeAlignSize),
                Tag::Int(align),
                Tag::Text(Text::ArgTypeName),
                Tag::Text(name),
            ]),
        }
    }
}

/// The names of the texture coordinates.
const TEXCOORDS: [Text; 16] = [
    Text::Texcoord0,
    Text::Texcoord1,
    Text::Texcoord2,
    Text::Texcoord3,
    Text::Texcoord4,
    Text::Texcoord5,
    Text::Texcoord6,
    Text::Texcoord7,
    Text::Texcoord8,
    Text::Texcoord9,
    Text::Texcoord10,
    Text::Texcoord11,
    Text::Texcoord12,
    Text::Texcoord13,
    Text::Texcoord14,
    Text::Texcoord15,
];

/// The buffers, indexed by [`Buffer`].
static BUFFERS: [BufferInfo; BUFFER_COUNT] = [
    BufferInfo::pointer(Ty::V4F32Ptr, VS_FLOAT_CONST_SLOT, 16, Text::Float4),
    BufferInfo::layout(
        Ty::PosFixupPtr,
        VS_POS_FIXUP_SLOT,
        (20, 4),
        POS_FIXUP_LAYOUT,
        Text::PosFixupType,
    ),
    BufferInfo::layout(
        Ty::VsDrawPtr,
        VS_DRAW_SLOT,
        (192, 16),
        VS_DRAW_LAYOUT,
        Text::VsDrawType,
    ),
    BufferInfo::pointer(Ty::V4I32Ptr, VS_INT_CONST_SLOT, 16, Text::Int4),
    BufferInfo::scalar(Ty::I32Ptr, VS_BOOL_CONST_SLOT, Text::Uint),
    BufferInfo::scalar(Ty::I32Ptr, VS_CONST_ROWS_SLOT, Text::Uint),
    BufferInfo::pointer(Ty::V2F32Ptr, VS_LOD_SLOT, 8, Text::Float2),
    BufferInfo::pointer(Ty::V4F32Ptr, PS_FLOAT_CONST_SLOT, 16, Text::Float4),
    BufferInfo::scalar(Ty::F32Ptr, PS_ALPHA_REF_SLOT, Text::Float),
    BufferInfo::pointer(Ty::V4F32Ptr, PS_FOG_SLOT, 16, Text::Float4),
    BufferInfo::pointer(Ty::V4F32Ptr, PS_BUMP_ENV_SLOT, 16, Text::Float4),
    BufferInfo::pointer(Ty::V4F32Ptr, PS_LOD_BIAS_SLOT, 16, Text::Float4),
    BufferInfo::pointer(Ty::V2F32Ptr, PS_SUBTEXEL_SLOT, 8, Text::Float2),
    BufferInfo::layout(
        Ty::PsDrawPtr,
        PS_DRAW_SLOT,
        (16, 16),
        PS_DRAW_LAYOUT,
        Text::PsDrawType,
    ),
    BufferInfo::pointer(Ty::V4I32Ptr, PS_INT_CONST_SLOT, 16, Text::Int4),
    BufferInfo::scalar(Ty::I32Ptr, PS_BOOL_CONST_SLOT, Text::Uint),
];

/// No operands.
static NOTHING: Tags = Tags::new(&[]);
/// The type name of a `float4`, which ends most nodes.
static FLOAT4: Tags = Tags::new(&[Tag::Text(Text::ArgTypeName), Tag::Text(Text::Float4)]);
/// An attribute up to its location.
static ATTRIBUTE: Tags = Tags::new(&[Tag::Text(Text::VertexInput), Tag::Text(Text::LocationIndex)]);
/// An attribute past its location.
static ATTRIBUTE_TYPE: Tags = Tags::new(&[
    Tag::Int(1),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Float4),
]);
/// The fragment position.
static FRAGMENT_POSITION: Tags = Tags::new(&[
    Tag::Text(Text::Position),
    Tag::Text(Text::Center),
    Tag::Text(Text::NoPerspective),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Float4),
]);
/// A varying a pixel shader reads, up to its name.
static FRAGMENT_INPUT: Tags = Tags::new(&[Tag::Text(Text::FragmentInput)]);
/// An interpolated varying past its name.
static INTERPOLATED: Tags = Tags::new(&[
    Tag::Text(Text::Center),
    Tag::Text(Text::Perspective),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Float4),
]);
/// A varying the body interpolates, past its name.
static PULLED: Tags = Tags::new(&[
    Tag::Text(Text::InterpolationFunction),
    Tag::Text(Text::Perspective),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Float4),
]);
/// A flat varying past its name.
static FLAT: Tags = Tags::new(&[
    Tag::Text(Text::Flat),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Float4),
]);
/// The fog depth a pixel shader reads.
static FOG_Z_INPUT: Tags = Tags::new(&[
    Tag::Text(Text::FragmentInput),
    Tag::Text(Text::FogZ),
    Tag::Text(Text::Center),
    Tag::Text(Text::NoPerspective),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Float),
]);
/// The position within a point sprite.
static POINT_COORD: Tags = Tags::new(&[
    Tag::Text(Text::PointCoord),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Float2),
]);
/// The facing of the primitive.
static FRONT_FACING: Tags = Tags::new(&[
    Tag::Text(Text::FrontFacing),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Bool),
]);
/// The samples the primitive covers.
static COVERED_SAMPLES: Tags = Tags::new(&[
    Tag::Text(Text::SampleMaskIn),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Uint),
]);
/// The number of the vertex.
static VERTEX_NUMBER: Tags = Tags::new(&[
    Tag::Text(Text::VertexId),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Uint),
]);
/// A texture up to its slot.
static TEXTURE: Tags = Tags::new(&[Tag::Text(Text::Texture), Tag::Text(Text::LocationIndex)]);
/// The four kinds of texture past the slot.
static TEXTURE_2D: Tags = texture_type(Text::Texture2dType);
static TEXTURE_CUBE: Tags = texture_type(Text::TextureCubeType);
static TEXTURE_3D: Tags = texture_type(Text::Texture3dType);
static DEPTH_2D: Tags = texture_type(Text::Depth2dType);
/// A sampler up to its slot.
static SAMPLER: Tags = Tags::new(&[Tag::Text(Text::Sampler), Tag::Text(Text::LocationIndex)]);
/// A sampler past its slot.
static SAMPLER_TYPE: Tags = Tags::new(&[
    Tag::Int(1),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::SamplerType),
]);
/// The clip position.
static CLIP_POSITION: Tags = Tags::new(&[
    Tag::Text(Text::Position),
    Tag::Text(Text::Invariant),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Float4),
]);
/// A varying a vertex shader writes, up to its name.
static VERTEX_OUTPUT: Tags = Tags::new(&[Tag::Text(Text::VertexOutput)]);
/// The fog depth a vertex shader writes.
static FOG_Z_OUTPUT: Tags = Tags::new(&[
    Tag::Text(Text::VertexOutput),
    Tag::Text(Text::FogZ),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Float),
]);
/// The point size.
static POINT_SIZE: Tags = Tags::new(&[
    Tag::Text(Text::PointSize),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Float),
]);
/// The clip distances up to their count.
static CLIP_DISTANCES: Tags = Tags::new(&[
    Tag::Text(Text::ClipDistance),
    Tag::Text(Text::ClipDistanceArraySize),
]);
/// The type name of a `float`.
static FLOAT: Tags = Tags::new(&[Tag::Text(Text::ArgTypeName), Tag::Text(Text::Float)]);
/// A render target up to its slot.
static RENDER_TARGET: Tags = Tags::new(&[Tag::Text(Text::RenderTarget)]);
/// A render target past its slot.
static RENDER_TARGET_TYPE: Tags = Tags::new(&[
    Tag::Int(0),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Float4),
]);
/// The fragment depth.
static DEPTH: Tags = Tags::new(&[
    Tag::Text(Text::Depth),
    Tag::Text(Text::DepthQualifier),
    Tag::Text(Text::Any),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Float),
]);
/// The sample mask.
static SAMPLE_MASK: Tags = Tags::new(&[
    Tag::Text(Text::SampleMask),
    Tag::Text(Text::ArgTypeName),
    Tag::Text(Text::Uint),
]);

impl Argument {
    /// The type of the parameter.
    #[must_use]
    pub fn ty(self) -> Ty {
        match self {
            Self::Attribute(_) | Self::Position | Self::Varying(_) | Self::FlatVarying(_) => {
                Ty::V4F32
            }
            Self::FogZ => Ty::F32,
            Self::PointCoord => Ty::V2F32,
            Self::FrontFacing => Ty::I1,
            Self::PulledVarying(_) => Ty::Interpolant,
            Self::VertexNumber | Self::CoveredSamples => Ty::I32,
            Self::Buffer(buffer) => BUFFERS[buffer as usize].ty,
            Self::Texture(kind, _) => match kind {
                TextureKind::Color2d => Ty::Texture2d,
                TextureKind::Cube => Ty::TextureCube,
                TextureKind::Volume => Ty::Texture3d,
                TextureKind::Depth2d => Ty::Depth2d,
            },
            Self::Sampler(_) => Ty::Sampler,
        }
    }

    /// The attributes of the parameter.
    #[must_use]
    pub fn parameter(self) -> Parameter {
        match self {
            Self::Buffer(buffer) => {
                let info = &BUFFERS[buffer as usize];
                if info.is_reference {
                    Parameter::Reference(info.align, info.size)
                } else {
                    Parameter::Pointer
                }
            }
            Self::Sampler(_) => Parameter::Sampler,
            _ => Parameter::Plain,
        }
    }

    /// The node that binds the argument.
    #[must_use]
    pub fn node(self) -> Node {
        match self {
            Self::Attribute(location) => Node {
                before: &ATTRIBUTE,
                middle: Middle::Int(u32::from(location)),
                after: &ATTRIBUTE_TYPE,
            },
            Self::Position => constant(&FRAGMENT_POSITION),
            Self::Varying(semantic) => Node {
                before: &FRAGMENT_INPUT,
                middle: Middle::Name(semantic),
                after: &INTERPOLATED,
            },
            Self::PulledVarying(semantic) => Node {
                before: &FRAGMENT_INPUT,
                middle: Middle::Name(semantic),
                after: &PULLED,
            },
            Self::FlatVarying(semantic) => Node {
                before: &FRAGMENT_INPUT,
                middle: Middle::Name(semantic),
                after: &FLAT,
            },
            Self::FogZ => constant(&FOG_Z_INPUT),
            Self::PointCoord => constant(&POINT_COORD),
            Self::FrontFacing => constant(&FRONT_FACING),
            Self::CoveredSamples => constant(&COVERED_SAMPLES),
            Self::VertexNumber => constant(&VERTEX_NUMBER),
            Self::Buffer(buffer) => constant(&BUFFERS[buffer as usize].node),
            Self::Texture(kind, slot) => Node {
                before: &TEXTURE,
                middle: Middle::Int(u32::from(slot)),
                after: match kind {
                    TextureKind::Color2d => &TEXTURE_2D,
                    TextureKind::Cube => &TEXTURE_CUBE,
                    TextureKind::Volume => &TEXTURE_3D,
                    TextureKind::Depth2d => &DEPTH_2D,
                },
            },
            Self::Sampler(slot) => Node {
                before: &SAMPLER,
                middle: Middle::Int(u32::from(slot)),
                after: &SAMPLER_TYPE,
            },
        }
    }
}

impl Output {
    /// The type of the output's value.
    #[must_use]
    pub const fn ty(self) -> Ty {
        match self {
            Self::Position | Self::Varying(_) | Self::Color(_) => Ty::V4F32,
            Self::FogZ | Self::PointSize | Self::Depth => Ty::F32,
            Self::ClipDistances => Ty::ClipDistances,
            Self::SampleMask => Ty::I32,
        }
    }

    /// The node that binds the output; `clip_distances` is the length of that array.
    #[must_use]
    pub fn node(self, clip_distances: u32) -> Node {
        match self {
            Self::Position => constant(&CLIP_POSITION),
            Self::Varying(semantic) => Node {
                before: &VERTEX_OUTPUT,
                middle: Middle::Name(semantic),
                after: &FLOAT4,
            },
            Self::FogZ => constant(&FOG_Z_OUTPUT),
            Self::PointSize => constant(&POINT_SIZE),
            Self::ClipDistances => Node {
                before: &CLIP_DISTANCES,
                middle: Middle::Int(clip_distances),
                after: &FLOAT,
            },
            Self::Color(slot) => Node {
                before: &RENDER_TARGET,
                middle: Middle::Int(u32::from(slot)),
                after: &RENDER_TARGET_TYPE,
            },
            Self::Depth => constant(&DEPTH),
            Self::SampleMask => constant(&SAMPLE_MASK),
        }
    }
}

/// The fixed string naming a varying, or `None` for a name only some shaders have.
///
/// Both stages of every pipeline declare the fixed set; see `dxso::link`.
#[must_use]
pub const fn fixed_name(semantic: Semantic) -> Option<u32> {
    let text = match (semantic.usage(), semantic.index()) {
        (DeclUsage::Position, 1) => Text::Position1,
        (DeclUsage::Texcoord, index) => TEXCOORDS[index as usize],
        (DeclUsage::Color, 0) => Text::Color0,
        (DeclUsage::Color, 1) => Text::Color1,
        (DeclUsage::Fog, 0) => Text::Fog,
        _ => return None,
    };
    Some(metadata_id(&Tag::Text(text)))
}

const fn constant(tags: &'static Tags) -> Node {
    Node {
        before: tags,
        middle: Middle::None,
        after: &NOTHING,
    }
}

const fn texture_type(name: Text) -> Tags {
    Tags::new(&[
        Tag::Int(1),
        Tag::Text(Text::Sample),
        Tag::Text(Text::ArgTypeName),
        Tag::Text(name),
    ])
}
