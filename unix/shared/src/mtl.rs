//! Metal wire values shared between the Windows PE side and the macOS Unix side.
//!
//! The PE side is `d3d9.dll` and `mtld3d.dll`; the Unix side is `mtld3d.so`.
//!
//! Every integer that crosses the PE/Unix boundary with symbolic meaning
//! lives here as a typed `#[repr(u32)]` enum or `bitflags!` struct — never a
//! magic literal at a call site, never a per-side `const` restatement.
//!
//! Discriminant values match the corresponding `objc2_metal` enum
//! wherever a native Metal counterpart exists.
//!
//! ## Soundness
//!
//! The `#[repr(u32)]` enums below appear as fields of `#[repr(C, align(8))]`
//! thunk param structs. Reading an enum field whose bit pattern is not a
//! declared variant is undefined behavior. The mtld3d build model makes this
//! sound: `d3d9.dll`, `mtld3d.dll`, and `mtld3d.so` are rebuilt atomically by
//! `make` and installed together by `make install`, so every side sees the
//! same `mtl` definitions. Any wire-format change (new variant, new
//! discriminant) is a coupled edit across both sides in the same commit.
//!
//! When a thunk param carries a polymorphic `u32` whose interpretation
//! depends on another field (e.g. `Command::param_a`, whose meaning depends
//! on `Command::cmd`), typed decoding uses `Enum::from_repr(raw) ->
//! Option<Self>` from `strum::FromRepr`. Never cast, never transmute.

use core::sync::atomic::{AtomicU64, Ordering};

use bitflags::bitflags;

/// Concrete depth extraction kernel, selected from the source texture's planes and samples.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthTransferKind {
    Depth = 0,
    DepthStencil = 1,
    MultisampleDepth = 2,
    MultisampleDepthStencil = 3,
}

/// Native planes returned by one texture readback submission.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadbackPlanes {
    /// The format's ordinary color layout.
    Color = 0,
    /// Float32 depth only.
    Depth = 1,
    /// Float32 depth followed by an independently pitched byte stencil plane.
    DepthStencil = 2,
}

use strum::FromRepr;

/// `MTLStorageMode` wire encoding. Matches the native Metal enum values.
///
/// `Managed` (1) is left out: it exists only on a GPU without unified
/// memory, which mtld3d does not run on.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum StorageMode {
    Shared = 0,
    Private = 2,
    Memoryless = 3,
}

/// `MTLPixelFormat` wire encoding.
///
/// Discriminants match `objc2_metal::MTLPixelFormat` raw values. Only formats
/// mtld3d actually plumbs are listed — adding a new format is a coupled edit:
/// add the variant here, update encoder on the PE side, update the exhaustive
/// decode on the Unix side.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum PixelFormat {
    A8Unorm = 1,
    R8Unorm = 10,
    /// 16-bit single-channel unorm.
    ///
    /// D3D9 `D3DFMT_L16` (luminance) promotes here with a `.rrr1` swizzle.
    R16Unorm = 20,
    /// 16-bit single-channel float. D3D9 `D3DFMT_R16F`.
    R16Float = 25,
    Rg8Unorm = 30,
    Rg8Snorm = 32,
    /// 16-bit packed 5/6/5. D3D9 `D3DFMT_R5G6B5`.
    B5G6R5Unorm = 40,
    /// 16-bit packed 4/4/4/4. D3D9 `D3DFMT_A4R4G4B4` (with a sampler swizzle).
    Abgr4Unorm = 42,
    /// 16-bit packed 5/5/5/1. D3D9 `D3DFMT_A1R5G5B5`.
    Bgr5A1Unorm = 43,
    /// 32-bit two-channel unorm. D3D9 `D3DFMT_G16R16`.
    Rg16Unorm = 60,
    /// Signed normalized 16-bit U/V. D3D9 `D3DFMT_V16U16`.
    Rg16Snorm = 62,
    /// 32-bit single-channel float. D3D9 `D3DFMT_R32F`.
    R32Float = 55,
    /// 16-bit two-channel float. D3D9 `D3DFMT_G16R16F`.
    Rg16Float = 65,
    /// 32-bit four-channel unorm in R, G, B, A memory order.
    ///
    /// D3D9 `D3DFMT_A8B8G8R8` and `D3DFMT_X8B8G8R8`, whose channels sit in
    /// the reverse order of the `A8R8G8B8` family that backs `Bgra8Unorm`.
    Rgba8Unorm = 70,
    /// sRGB-encoded twin of `Rgba8Unorm`.
    Rgba8UnormSrgb = 71,
    /// Signed normalized 8-bit U/V/W/Q. D3D9 `D3DFMT_Q8W8V8U8`.
    Rgba8Snorm = 72,
    Bgra8Unorm = 80,
    /// sRGB-encoded twin of `Bgra8Unorm`.
    ///
    /// Pixels are stored in gamma space and the GPU applies `sRGB → linear`
    /// on read / `linear → sRGB` on write. Used as the pixel format of a
    /// `newTextureViewWithPixelFormat:` over a `Bgra8Unorm` texture when a
    /// sampler requests `D3DSAMP_SRGBTEXTURE`.
    Bgra8UnormSrgb = 81,
    /// Packed normalized R10/G10/B10/A2 from low to high bits. D3D9 `D3DFMT_A2B10G10R10`.
    Rgb10A2Unorm = 90,
    /// Packed normalized B10/G10/R10/A2 from low to high bits. D3D9 `D3DFMT_A2R10G10B10`.
    Bgr10A2Unorm = 94,
    /// 64-bit two-channel float. D3D9 `D3DFMT_G32R32F`.
    Rg32Float = 105,
    /// 64-bit four-channel unorm. D3D9 `D3DFMT_A16B16G16R16`.
    Rgba16Unorm = 110,
    /// Signed normalized 16-bit U/V/W/Q. D3D9 `D3DFMT_Q16W16V16U16`.
    Rgba16Snorm = 112,
    /// 64-bit four-channel float. D3D9 `D3DFMT_A16B16G16R16F`.
    Rgba16Float = 115,
    /// 128-bit four-channel float. D3D9 `D3DFMT_A32B32G32R32F`.
    Rgba32Float = 125,
    Bc1Rgba = 130,
    /// sRGB-encoded twin of `Bc1Rgba` (DXT1).
    Bc1RgbaSrgb = 131,
    Bc2Rgba = 132,
    /// sRGB-encoded twin of `Bc2Rgba` (DXT3).
    Bc2RgbaSrgb = 133,
    Bc3Rgba = 134,
    /// sRGB-encoded twin of `Bc3Rgba` (DXT5).
    Bc3RgbaSrgb = 135,
    /// Single-channel block-compressed unorm (BC4). D3D9 `D3DFMT_ATI1` (ATI1N).
    Bc4RUnorm = 140,
    /// Two-channel block-compressed unorm (BC5). D3D9 `D3DFMT_ATI2` (ATI2N, 3Dc).
    Bc5RgUnorm = 142,
    /// Depth-only 32-bit float depth attachment.
    ///
    /// Apple Silicon has no 24-bit depth format, so D3D9 D24X8 / D24 / D32 /
    /// D16 all promote here. Sampleable when the texture is created with
    /// `MTLTextureUsage::ShaderRead` (sampleable shadow maps).
    Depth32Float = 252,
    /// Combined 32-bit float depth + 8-bit stencil.
    ///
    /// D3D9 D24S8 / D24FS8 / INTZ promote here.
    Depth32FloatStencil8 = 260,
}

impl PixelFormat {
    /// The sRGB-encoded twin of a linear color format, if one exists.
    ///
    /// Only the two 8-bit four-channel unorms and the BC1/2/3 compressed
    /// colour families have sRGB pairs in mtld3d's wire today. Depth
    /// formats, single-channel formats (A8/R8) and float formats have no
    /// sRGB encoding.
    ///
    /// Drives both sRGB render states. `create_texture` eagerly creates a
    /// view of the sRGB twin next to every colour texture whose format has
    /// one; `D3DSAMP_SRGBTEXTURE=1` selects it as the sampled view, and
    /// `D3DRS_SRGBWRITEENABLE=1` attaches it as the render pass's colour
    /// attachment so the hardware encodes after the blender. A colour target
    /// whose format returns `None` here takes no sRGB write and is written
    /// linear under the state, as D3D9 writes such a format.
    ///
    /// Returning `None` means the linear format is the only thing mtld3d
    /// supports — callers fall back to the linear view with a once-per-id
    /// info line.
    #[must_use]
    pub const fn srgb_twin(self) -> Option<Self> {
        match self {
            Self::Rgba8Unorm => Some(Self::Rgba8UnormSrgb),
            Self::Bgra8Unorm => Some(Self::Bgra8UnormSrgb),
            Self::Bc1Rgba => Some(Self::Bc1RgbaSrgb),
            Self::Bc2Rgba => Some(Self::Bc2RgbaSrgb),
            Self::Bc3Rgba => Some(Self::Bc3RgbaSrgb),
            _ => None,
        }
    }

    /// The addressable block of this format: its pixel extent and its size.
    ///
    /// Uncompressed formats address one pixel per block, so the extent is
    /// 1x1 and the size is the pixel size. The BC families address a 4x4
    /// pixel block. A row of `w` pixels occupies `ceil(w / block width) *
    /// block bytes`, which is what turns the pixel region of a buffer copy
    /// into the byte footprint it reads or writes.
    ///
    /// The match is exhaustive on purpose: a new format has to state its
    /// block rather than inherit a default that is wrong for a compressed
    /// one.
    #[must_use]
    pub const fn block_layout(self) -> BlockLayout {
        match self {
            Self::A8Unorm | Self::R8Unorm => BlockLayout::pixel(1),
            Self::R16Unorm
            | Self::R16Float
            | Self::Rg8Unorm
            | Self::Rg8Snorm
            | Self::B5G6R5Unorm
            | Self::Abgr4Unorm
            | Self::Bgr5A1Unorm => BlockLayout::pixel(2),
            Self::R32Float
            | Self::Rg16Unorm
            | Self::Rg16Snorm
            | Self::Rg16Float
            | Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Rgba8Snorm
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb
            | Self::Rgb10A2Unorm
            | Self::Bgr10A2Unorm
            | Self::Depth32Float => BlockLayout::pixel(4),
            Self::Rg32Float
            | Self::Rgba16Unorm
            | Self::Rgba16Snorm
            | Self::Rgba16Float
            | Self::Depth32FloatStencil8 => BlockLayout::pixel(8),
            Self::Rgba32Float => BlockLayout::pixel(16),
            Self::Bc1Rgba | Self::Bc1RgbaSrgb | Self::Bc4RUnorm => BlockLayout::compressed(8),
            Self::Bc2Rgba
            | Self::Bc2RgbaSrgb
            | Self::Bc3Rgba
            | Self::Bc3RgbaSrgb
            | Self::Bc5RgUnorm => BlockLayout::compressed(16),
        }
    }
}

/// The unit a pixel format addresses: its pixel extent and its byte size.
///
/// Sizing a copy in bytes goes through this rather than through a pixel
/// size, because a block-compressed format has no per-pixel size: a BC1
/// row of 3 pixels is one 8-byte block, the same as a row of 4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockLayout {
    width: u32,
    height: u32,
    bytes: u32,
}

impl BlockLayout {
    /// The layout of a format that is not on the mtld3d wire.
    ///
    /// One byte per pixel is the smallest footprint a format can have, so a
    /// bounds check that falls back to it stays permissive: it never rejects
    /// a copy whose real footprint it could not compute.
    #[must_use]
    pub const fn unmapped() -> Self {
        Self::pixel(1)
    }

    /// Pixels one block spans horizontally.
    #[must_use]
    pub const fn width(self) -> u32 {
        self.width
    }

    /// Pixels one block spans vertically.
    #[must_use]
    pub const fn height(self) -> u32 {
        self.height
    }

    /// Bytes one block occupies.
    #[must_use]
    pub const fn bytes(self) -> u32 {
        self.bytes
    }

    /// A format that addresses a single pixel of `bytes` bytes.
    const fn pixel(bytes: u32) -> Self {
        Self {
            width: 1,
            height: 1,
            bytes,
        }
    }

    /// A format that addresses a 4x4 pixel block of `bytes` bytes.
    ///
    /// Every block-compressed format mtld3d plumbs is a BC family member,
    /// and all of them are 4x4.
    const fn compressed(bytes: u32) -> Self {
        Self {
            width: 4,
            height: 4,
            bytes,
        }
    }
}

/// `MTLLoadAction` wire encoding for render-pass color/depth attachments.
///
/// Discriminants match the native `MTLLoadAction` enum so the unix side can
/// pass them through to `setLoadAction:` without re-mapping.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum LoadAction {
    DontCare = 0,
    Load = 1,
    Clear = 2,
}

/// `MTLStoreAction` wire encoding for render-pass color/depth/stencil attachments.
///
/// Discriminants match the native `MTLStoreAction` enum. The two resolve
/// variants are only legal on an attachment whose texture is multisampled and
/// whose descriptor names a single-sample resolve texture; `MultisampleResolve`
/// additionally discards the multisample content, so it is emitted only where
/// the load/store rules already decided the attachment itself is dead.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum StoreAction {
    DontCare = 0,
    Store = 1,
    MultisampleResolve = 2,
    StoreAndMultisampleResolve = 3,
}

impl StoreAction {
    /// The variant that also resolves into the attachment's resolve texture.
    ///
    /// `Store` keeps the multisample content for a later pass in the same
    /// submission; `DontCare` drops it once the resolve has been taken.
    #[must_use]
    pub const fn with_resolve(self) -> Self {
        match self {
            Self::DontCare | Self::MultisampleResolve => Self::MultisampleResolve,
            Self::Store | Self::StoreAndMultisampleResolve => Self::StoreAndMultisampleResolve,
        }
    }
}

/// `MTLVisibilityResultMode` wire encoding.
///
/// Matches the native Metal enum: `Disabled = 0`, `Boolean = 1`,
/// `Counting = 2`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum VisibilityResultMode {
    Disabled = 0,
    Boolean = 1,
    Counting = 2,
}

/// `MTLCompareFunction` wire encoding.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum CompareFunc {
    Never = 0,
    Less = 1,
    Equal = 2,
    LessEqual = 3,
    Greater = 4,
    NotEqual = 5,
    GreaterEqual = 6,
    Always = 7,
}

/// `MTLStencilOperation` wire encoding.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum StencilOp {
    Keep = 0,
    Zero = 1,
    Replace = 2,
    IncrementClamp = 3,
    DecrementClamp = 4,
    Invert = 5,
    IncrementWrap = 6,
    DecrementWrap = 7,
}

/// `MTLBlendFactor` wire encoding.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum BlendFactor {
    Zero = 0,
    One = 1,
    SourceColor = 2,
    OneMinusSourceColor = 3,
    SourceAlpha = 4,
    OneMinusSourceAlpha = 5,
    DestinationAlpha = 6,
    OneMinusDestinationAlpha = 7,
    DestinationColor = 8,
    OneMinusDestinationColor = 9,
    SourceAlphaSaturated = 10,
    BlendColor = 11,
    OneMinusBlendColor = 12,
}

/// `MTLBlendOperation` wire encoding.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum BlendOperation {
    Add = 0,
    Subtract = 1,
    ReverseSubtract = 2,
    Min = 3,
    Max = 4,
}

/// `MTLPrimitiveType` wire encoding.
///
/// Appears in `Command::param_a` for `DrawPrimitives` /
/// `DrawIndexedPrimitives` — decode via `PrimitiveType::from_repr` on the
/// Unix side.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum PrimitiveType {
    Point = 0,
    Line = 1,
    LineStrip = 2,
    Triangle = 3,
    TriangleStrip = 4,
}

/// `MTLCullMode` wire encoding.
///
/// Appears in `Command::param_a` for `SetCullMode` — decode via
/// `CullMode::from_repr` on the Unix side.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum CullMode {
    None = 0,
    Front = 1,
    Back = 2,
}

/// `MTLTriangleFillMode` wire encoding for dynamic triangle rasterization.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, FromRepr)]
pub enum TriangleFillMode {
    Fill = 0,
    Lines = 1,
}

/// `MTLIndexType` wire encoding.
///
/// Appears packed into the low 8 bits of `Command::param_d` for
/// `DrawIndexedPrimitives` — decode via `IndexType::from_repr` on the Unix
/// side.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum IndexType {
    UInt16 = 0,
    UInt32 = 1,
}

/// `MTLSamplerMinMagFilter` wire encoding.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum MinMagFilter {
    Nearest = 0,
    Linear = 1,
}

/// `MTLSamplerMipFilter` wire encoding.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum MipFilter {
    NotMipmapped = 0,
    Nearest = 1,
    Linear = 2,
}

/// `MTLSamplerAddressMode` wire encoding.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum AddressMode {
    ClampToEdge = 0,
    MirrorClampToEdge = 1,
    Repeat = 2,
    MirrorRepeat = 3,
    ClampToZero = 4,
    ClampToBorderColor = 5,
}

/// `MTLSamplerBorderColor` wire encoding: the three presets Metal offers.
///
/// A D3D9 border colour that is not one of them falls back to opaque black
/// on the PE side, which logs the substitution once per colour.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum BorderColor {
    TransparentBlack = 0,
    OpaqueBlack = 1,
    OpaqueWhite = 2,
}

/// Resource kind for `DestroyResourcesBulkParams`.
///
/// The Unix side dispatches on this to release the matching MTL protocol type
/// — every release reduces to `objc_release`, but the typed enum keeps the
/// wire format honest and the dispatch exhaustive.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum DestroyKind {
    Buffer = 0,
    Texture = 1,
    RenderPipeline = 2,
    ShaderLibrary = 3,
    ShaderFunction = 4,
    SamplerState = 5,
    DepthStencilState = 6,
    ComputePipeline = 7,
}

/// `MTLTextureSwizzle` wire encoding for per-channel texture-view swizzles.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum Swizzle {
    Zero = 0,
    One = 1,
    Red = 2,
    Green = 3,
    Blue = 4,
    Alpha = 5,
}

/// `MTLVertexFormat` wire encoding.
///
/// Only the formats mtld3d emits from `decl_type_to_metal_format` on the PE
/// side are listed. `Invalid` is the sentinel for a D3DDECLTYPE the project
/// doesn't map (caller drops the element). Discriminants match
/// `objc2_metal::MTLVertexFormat` raw values.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum VertexFormat {
    Invalid = 0,
    UChar4 = 3,
    UChar4Normalized = 9,
    UChar4NormalizedBgra = 42,
    Short2 = 16,
    Short4 = 17,
    UShort2Normalized = 20,
    UShort4Normalized = 21,
    Short2Normalized = 22,
    Short4Normalized = 23,
    Half2 = 25,
    Half4 = 27,
    Float = 28,
    Float2 = 29,
    Float3 = 30,
    Float4 = 31,
}

impl VertexFormat {
    /// Bytes one element of this format occupies in a vertex buffer; 0 for `Invalid`.
    #[must_use]
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::Invalid => 0,
            Self::UChar4
            | Self::UChar4Normalized
            | Self::UChar4NormalizedBgra
            | Self::Short2
            | Self::UShort2Normalized
            | Self::Short2Normalized
            | Self::Half2
            | Self::Float => 4,
            Self::Short4
            | Self::UShort4Normalized
            | Self::Short4Normalized
            | Self::Half4
            | Self::Float2 => 8,
            Self::Float3 => 12,
            Self::Float4 => 16,
        }
    }
}

/// `MTLVertexStepFunction` wire encoding for one vertex buffer layout.
///
/// Discriminants match the native Metal enum. `Constant` is the layout of a
/// stream the declaration references but nothing feeds: every vertex and
/// instance reads offset 0 of whatever is bound, with `step_rate` 0. Metal
/// has no zero-stride layout, so it is also how a `D3DSTREAMSOURCE_INSTANCEDATA`
/// stream with frequency 0 is expressed.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum VertexStepFunction {
    Constant = 0,
    PerVertex = 1,
    PerInstance = 2,
}

/// Vertex-stage buffer slots the D3D9 vertex streams occupy.
///
/// Stream `n` of `SetStreamSource` binds at Metal vertex buffer index `n`,
/// so the slot count equals `D3DCAPS9::MaxStreams`. mtld3d's own vertex
/// uniforms sit above this range (see [`VS_POS_FIXUP_SLOT`]).
pub const VERTEX_STREAM_SLOTS: u32 = 16;

/// Entries in a Metal vertex descriptor's attribute table.
///
/// Every `[[attribute(N)]]` a vertex function declares, and every
/// `attr_index` a pipeline recipe carries, is below this.
pub const VERTEX_ATTRIBUTE_SLOTS: u32 = 31;

/// Vertex-stage buffer slot of the half-pixel rasterization fixup uniform.
///
/// The three uniform slots sit at the top of Metal's 31-entry vertex buffer
/// table so no D3D9 stream index can collide with them. Shared by the MSL
/// emitters (`[[buffer(N)]]`) and the encoder's `setVertexBytes` binds.
pub const VS_POS_FIXUP_SLOT: u32 = 28;

/// Vertex-stage buffer slot of the runtime integer constant table (`vs_i`).
pub const VS_INT_CONST_SLOT: u32 = 29;

/// Vertex-stage buffer slot of the runtime boolean constant bitmask (`vs_b`).
///
/// One `uint`: bit N is `bN`. Bound only for a VS that reads a boolean
/// constant no `defb` defines.
pub const VS_BOOL_CONST_SLOT: u32 = 26;

/// Vertex-stage buffer slot of the float constant table (`vs_c`).
pub const VS_FLOAT_CONST_SLOT: u32 = 30;

/// Vertex-stage buffer slot of the per-draw `VsDraw` uniform.
///
/// Point size, its clamp range and the point scale factors, serialised by
/// `mtld3d_core::vs_draw` and read by both vertex-shader emitters.
pub const VS_DRAW_SLOT: u32 = 27;

/// Vertex-stage buffer slot of the per-sampler LOD table (`vs_lod`).
///
/// One `float2` row per vertex sampler slot, `(offset, floor)`: a `texldl`
/// samples `level(max(lod + offset, floor))`, which carries the texture's
/// `SetLOD`, `D3DSAMP_MIPMAPLODBIAS` and the finest level the slot may
/// sample, since Metal applies no sampler LOD clamp to an explicit level.
/// Bound only for a draw whose vertex shader samples a slot that needs it.
pub const VS_LOD_SLOT: u32 = 25;

/// Vertex-stage buffer slot of the number of float constant rows bound (`vs_rows`).
///
/// One `uint`, never zero: a relative read (`c[a0.x + n]`) at or past it is
/// zero. Bound only for a draw whose vertex shader has such a read.
pub const VS_CONST_ROWS_SLOT: u32 = 24;

/// Metal's `setVertexBytes`/`setFragmentBytes` payload cap in bytes.
///
/// A larger inline payload (a `DrawPrimitiveUP` vertex stream past ~200
/// vertices) cannot be bound inline: the unix side copies it into its upload
/// ring and binds that buffer instead, and the PE side counts such draws.
pub const SET_BYTES_MAX: usize = 4096;

/// Presents that can be pending on one queue at once.
///
/// A present is pending from its frame's commit until the presenter commits
/// the present buffer, and while it is pending a later submit may have to
/// copy the frame it shows into a snapshot slot. What bounds the count is
/// the PE pipeline: the present-bearing frames it can hold ahead of the
/// frame the API thread records, which a read-back's barrier hurries past
/// the presenter all at once. One frame sits in the channel to the encoder,
/// one on the encoder while it waits for a payload, one in each payload the
/// submit stage owns, and the pacing rule leaves one present pending while
/// the next submit waits for it. The encoder asserts the sum against its
/// caps at compile time; the presenter sizes its slot array with it.
pub const PRESENT_PIPELINE_DEPTH: usize = 5;

/// Fragment-stage buffer slot of the float constant table (`ps_c`).
///
/// The MSL emitters write this slot and the three below it as literals.
pub const PS_FLOAT_CONST_SLOT: u32 = 15;

/// Fragment-stage buffer slot of the alpha test's reference value.
pub const PS_ALPHA_REF_SLOT: u32 = 14;

/// Fragment-stage buffer slot of the fog colour and parameters.
pub const PS_FOG_SLOT: u32 = 13;

/// Fragment-stage buffer slot of the bump environment matrices and luminance.
pub const PS_BUMP_ENV_SLOT: u32 = 12;

/// Fragment-stage buffer slot of the runtime integer constant table (`ps_i`).
///
/// The fragment uniforms count down from 15 (`ps_c`, alpha ref, fog, bump
/// env at 15..12); the two constant files sit below them, then the LOD-bias
/// table, the `PsDraw` uniform and the sub-texel table at 9..7. Bound only
/// for a PS that reads an integer constant no `defi` defines.
pub const PS_INT_CONST_SLOT: u32 = 11;

/// Fragment-stage buffer slot of the runtime boolean constant bitmask (`ps_b`).
///
/// One `uint`: bit N is `bN`. Bound only for a PS that reads a boolean
/// constant no `defb` defines.
pub const PS_BOOL_CONST_SLOT: u32 = 10;

/// Fragment-stage buffer slot of the per-sampler LOD-bias table (`lod_bias`).
///
/// One `float4` row per fragment sampler slot: `.x` is `D3DSAMP_MIPMAPLODBIAS`
/// as a clamped float, `.y` is `exp2(.x)` so an explicit-gradient sample can
/// scale its derivatives instead of adding a bias Metal does not accept there.
/// Metal has no sampler-level LOD bias, so the value is applied at the sample
/// site; bound only for a draw whose bound stages carry a non-zero bias.
pub const PS_LOD_BIAS_SLOT: u32 = 9;

/// Fragment-stage buffer slot of the per-draw `PsDraw` uniform.
///
/// One `float4`: `.xy` are the logical pixels per render pixel of the bound
/// colour target, which a `ps_3_0` `vPos` read applies to the rasterized
/// position so the register stays in the space D3D9 reports under
/// `render.scale`. Bound only for a draw whose pixel shader declares `vPos`
/// into a target rasterized below the reported resolution.
pub const PS_DRAW_SLOT: u32 = 8;

/// Fragment-stage buffer slot of the per-sampler sub-texel offset table (`subtexel`).
///
/// One `float2` per fragment sampler slot: half of D3D's 1/256-texel step of
/// the texture bound there, `(1/512) / size` of the Metal texture's level 0.
/// A coarser level gets a proportionally smaller step, which still settles an
/// on-edge sample, since the interpolation error it covers shrinks the same
/// way. A point-filtered 2D colour sample adds its row to the coordinate
/// (`VariantKey::point_filter_mask`). Bound only for a draw whose shader
/// samples a point-filtered stage.
pub const PS_SUBTEXEL_SLOT: u32 = 7;

// The uniform slots must clear every stream slot and stay inside Metal's
// 31-entry vertex buffer table.
const _: () = {
    assert!(VS_DRAW_SLOT >= VERTEX_STREAM_SLOTS);
    assert!(VS_POS_FIXUP_SLOT >= VERTEX_STREAM_SLOTS);
    assert!(VS_INT_CONST_SLOT >= VERTEX_STREAM_SLOTS);
    assert!(VS_BOOL_CONST_SLOT >= VERTEX_STREAM_SLOTS);
    assert!(VS_FLOAT_CONST_SLOT >= VERTEX_STREAM_SLOTS);
    assert!(VS_LOD_SLOT >= VERTEX_STREAM_SLOTS);
    assert!(VS_CONST_ROWS_SLOT >= VERTEX_STREAM_SLOTS);
    assert!(VS_FLOAT_CONST_SLOT <= 30);
};

/// `BufferCreateDesc::kind` — what role the buffer plays on the PE side.
///
/// Mostly used to compose a human-readable `setLabel` for Xcode captures so
/// `MTLBuffer` rows surface as `mtld3d-vbib-…` / `mtld3d-vis-…` / etc. instead of
/// "Buffer (8KB)". The one exception is [`BufferKind::VbIbDevice`], which also
/// selects the Metal-allocated `StorageModePrivate` create path (no caller
/// backing) instead of `newBufferWithBytesNoCopy`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum BufferKind {
    /// Vertex / index buffer wrap (one per `BufferId`).
    VbIb = 0,
    /// Per-mip texture upload staging.
    TexStaging = 1,
    /// Per-frame visibility-result-pool buffer.
    Visibility = 2,
    /// Transient padded blit-source repack.
    Repack = 3,
    /// GPU-read device buffer for a `Staged` VB/IB — Metal-allocated `StorageModePrivate`.
    ///
    /// Written only by the staging-upload blit and bound as the draw's
    /// vertex/index source. `backing_ptr` is unused.
    VbIbDevice = 4,
}

bitflags! {
    /// Shape and view attributes for `TextureCreateDesc`.
    ///
    /// Kept in the descriptor slot formerly occupied by `has_swizzle`, so the
    /// PE to Unix wire layout remains 56 bytes while texture dimensionality is
    /// explicit instead of inferred from depth.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct TextureCreateFlags: u32 {
        const HAS_SWIZZLE = 1 << 0;
        const TYPE_3D = 1 << 1;
        const TYPE_CUBE = 1 << 2;
        /// Zero every subresource before handing the texture back.
        ///
        /// Set for a colour texture whose pixels are draw output rather than
        /// upload: nothing else ever writes it, so whatever a draw leaves
        /// untouched is what the application reads. D3D9 leaves initial
        /// contents undefined, but some applications rely on zeroed render
        /// targets. Clear colour targets at creation so untouched pixels read
        /// as black: an effect target composited in full but only ever drawn
        /// into in part must not carry another resource's content.
        ///
        /// Set for a depth texture too, whose depth and stencil planes are
        /// zeroed: a shader can sample its depth before anything renders into
        /// it, and an infinity or NaN left there spreads through its
        /// arithmetic. A stencil test cannot rely on the zero: a pass loads
        /// and stores a stencil plane no pass has written `DontCare`.
        const CLEAR_ON_CREATE = 1 << 3;
        /// The storage is the device record's shared-texture entry under this texture's id.
        ///
        /// Set for a texture an extended device opened through a
        /// `pSharedHandle`: `OpenSharedTexture` filed the storage another
        /// Direct3D runtime of the process created and draws into. The encoder
        /// adopts that storage instead of allocating one, and never clears it
        /// or replaces it with a new version.
        const SHARED = 1 << 4;
    }
}

bitflags! {
    /// Boolean device capabilities answered by the `GetDeviceInfo` thunk.
    ///
    /// One flags word carries every per-device yes/no the PE side needs for
    /// caps advertisement, so a single `GetDeviceInfo` call (cached process-
    /// wide on the PE side) serves all consumers. New device-dependent caps
    /// bits belong here, not in new thunks or new param fields. Bits 2 and 6
    /// are unassigned.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DeviceCapsFlags: u32 {
        /// Border-colour samplers are creatable (Mac2 family, not paravirtual).
        const SAMPLER_BORDER = 1 << 0;
        /// The device belongs to Metal's Apple GPU family (`supportsFamily(Apple2)`).
        ///
        /// Every Apple Silicon GPU, the virtual one of a macOS VM on Apple
        /// Silicon included, claims it, and no Intel or AMD GPU does.
        /// `CreateDevice` fails on a device without it: the layer relies on
        /// unified memory, the packed 16-bit pixel formats and 32-bit float
        /// filtering, which only this family guarantees.
        const APPLE_GPU = 1 << 1;
        /// `supportsTextureSampleCount:2` answered yes.
        const SAMPLE_COUNT_2 = 1 << 3;
        /// `supportsTextureSampleCount:4` answered yes.
        const SAMPLE_COUNT_4 = 1 << 4;
        /// `supportsTextureSampleCount:8` answered yes.
        const SAMPLE_COUNT_8 = 1 << 5;
        /// The device takes a visibility query offset up to 256 KB.
        ///
        /// Apple's Metal feature set tables give that maximum for the Apple7
        /// family and later and 65,528 bytes for Apple2 to Apple6, which
        /// therefore keep the smaller buffer. Sizes one occlusion-query
        /// visibility buffer.
        const VISIBILITY_OFFSET_256K = 1 << 7;
    }
}

impl DeviceCapsFlags {
    /// Whether `sample_count` is a creatable multisample texture count here.
    ///
    /// `1` (no multisampling) is always creatable. Every other count needs the
    /// matching bit the `GetDeviceInfo` thunk filled in from
    /// `supportsTextureSampleCount:`; counts mtld3d does not plumb answer
    /// `false` even when Metal would accept them.
    #[must_use]
    pub const fn supports_sample_count(self, sample_count: u32) -> bool {
        match sample_count {
            1 => true,
            2 => self.contains(Self::SAMPLE_COUNT_2),
            4 => self.contains(Self::SAMPLE_COUNT_4),
            8 => self.contains(Self::SAMPLE_COUNT_8),
            _ => false,
        }
    }
}

bitflags! {
    /// `TextureCreateDesc::usage_flags` bits.
    ///
    /// `RENDER_TARGET` requests `MTLTextureUsage::RenderTarget` so the
    /// texture can be bound as a color attachment. `DEPTH_STENCIL` requests
    /// RT usage for a depth/stencil pixel format — the Unix side still picks
    /// the Metal format from the adjacent `pixel_format` field; this bit only
    /// toggles the RT usage bit.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct TextureUsage: u32 {
        const RENDER_TARGET = 1 << 0;
        const DEPTH_STENCIL = 1 << 1;
    }
}

/// mtld3d user-facing `color.space` policy crossing PE→Unix on `AttachMetalLayerParams`.
///
/// Picked from `mtld3d.conf` (`color.space = passthrough | accurate`);
/// the unix side branches on this when selecting the
/// `CAMetalLayer.colorspace` tag.
///
/// `Passthrough` (the default) tags the layer with the display's own
/// `CGColorSpace`, so D3D9's untagged values land at the panel's native
/// primaries (max vibrance per display). `Accurate` overrides that with the
/// sRGB family (`kCGColorSpaceSRGB` for SDR, `kCGColorSpaceExtendedLinearSRGB`
/// for HDR), so guest assets authored against sRGB render with their
/// designer-intended hues instead of being stretched onto the panel's wider
/// gamut.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum ColorSpacePolicy {
    Passthrough = 0,
    Accurate = 1,
}

/// `cursor.software` policy crossing PE→Unix on `AttachMetalLayerParams`.
///
/// Picked from `mtld3d.conf` (`cursor.software = auto | true | false`, default
/// `false`). The unix side resolves it against the layer mode it just
/// configured and answers with `software_cursor_active`. The overlay window
/// sends the game window through the compositor in both modes, so it is off
/// unless asked for. `Auto` turns it on under HDR, where the hardware cursor
/// reads dim because macOS has no HDR cursor; `On` forces it.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum SoftwareCursorPolicy {
    Auto = 0,
    On = 1,
    Off = 2,
}

impl SoftwareCursorPolicy {
    /// Whether the software cursor is in use for a device whose layer is HDR or not.
    #[must_use]
    pub const fn resolve(self, hdr_active: bool) -> bool {
        match self {
            Self::Auto => hdr_active,
            Self::On => true,
            Self::Off => false,
        }
    }
}

/// Entries each cursor cache keeps, on both sides of the boundary.
///
/// The PE side's uploaded set mirrors the unix side's sprite store, and the
/// HCURSOR cache holds the same identities in hardware mode. One bound for all
/// of them keeps a stale mirror entry to one rejected hash-only request, which
/// the PE side answers by sending the pixels again.
pub const CURSOR_SPRITE_CACHE_ENTRIES: usize = 64;

bitflags! {
    /// Wanted state carried by `SetCursorOverlayParams`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct CursorOverlayFlags: u32 {
        /// The game's cursor is shown; clear = the overlay hides its sprite.
        const VISIBLE = 1 << 0;
        /// Visibility only, from the hardware cursor path: no sprite, `hash` is 0.
        ///
        /// The unix side's pointer watch needs to know when the game shows
        /// its cursor whatever draws it. This attachment takes ownership and
        /// clears the previous software sprite, so both paths cannot stay visible.
        const HARDWARE = 1 << 1;
        /// Win32 requests a hidden native cursor, including games drawing their own sprite.
        const NATIVE_HIDDEN = 1 << 2;
        /// Place the sprite at `(pos_x, pos_y)` inside `(guest_width, guest_height)`.
        ///
        /// Set while a fullscreen game hides the Win32 cursor and positions the D3D
        /// one itself. Without it the sprite follows the pointer.
        const HAS_POSITION = 1 << 3;
    }
}

bitflags! {
    /// Why a device's next `Present` shows its client surface again or follows its view's size.
    ///
    /// Written into the low half of the PE-side word
    /// `AttachMetalLayerParams::client_surface_request_ptr` names. The next
    /// `Present` that submits a frame takes the word. Under Wine it carries
    /// the reasons in `PresentClientSurfaceParams`, which has Wine show the
    /// client surface again. In a native build it resizes the back buffer to
    /// the size in the word's high half. A `u32` because it is a 4-byte field
    /// of the thunk; [`Self::pack`] gives the whole word.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct ClientSurfaceRequest: u32 {
        /// The client view the device's metal view sits in was hidden.
        const VIEW_HIDDEN = 1 << 0;
        /// The window was resized, re-framed or shown, or the native view's size in pixels changed.
        const CLIENT_AREA_CHANGED = 1 << 1;
        /// The device attached and has not submitted a frame since.
        ///
        /// Set by every Wine attach that holds a client surface, so the
        /// device's first submitted frame there always sends
        /// `PresentClientSurface`. That call is how the unix side learns the
        /// device has drawn, and it is the present after which Wine keeps the
        /// client view shown across window surface flushes.
        const ATTACHED = 1 << 2;
    }
}

impl ClientSurfaceRequest {
    /// The high half of the request word: the view's size in pixels, 16 bits each.
    pub const PIXELS: u64 = !0 << 32;
    /// A pending resize in the request word: its bit and the size it carries.
    pub const RESIZE: u64 = Self::PIXELS | Self::CLIENT_AREA_CHANGED.bits() as u64;

    /// The request word for `self` and the view's size in pixels, which saturates at 65535.
    ///
    /// The size rides with the request so the device reads it with the bits
    /// that ask for it, without asking the main thread. `None` packs zero.
    #[must_use]
    pub fn pack(self, pixels: Option<(u32, u32)>) -> u64 {
        let (width, height) = pixels.unwrap_or((0, 0));
        let half = |v: u32| u64::from(v.min(0xffff));
        (half(height) << 48) | (half(width) << 32) | u64::from(self.bits())
    }

    /// `word` with this request added to what is pending in it.
    ///
    /// A request with `CLIENT_AREA_CHANGED` replaces the pending size, with
    /// none for `None`: a view that collapsed since must not resize to its
    /// old size. Any other request leaves the pending size, and its own
    /// `pixels` are not read.
    #[must_use]
    pub fn add_to(self, word: u64, pixels: Option<(u32, u32)>) -> u64 {
        if self.contains(Self::CLIENT_AREA_CHANGED) {
            (word & !Self::PIXELS) | self.pack(pixels)
        } else {
            word | u64::from(self.bits())
        }
    }

    /// Add this request to the device's request word, as [`Self::add_to`] adds it.
    ///
    /// The exchange that lands is `Release`, paired with the `Acquire` of the
    /// swap that takes the word at the device's next `Present`, so what the
    /// writer did before asking is visible to the frame that answers it. A
    /// failed exchange is `Relaxed`: it only reloads the word for the next
    /// try, and nothing is read behind it.
    pub fn add_to_word(self, word: &AtomicU64, pixels: Option<(u32, u32)>) {
        word.update(Ordering::Release, Ordering::Relaxed, |pending| {
            self.add_to(pending, pixels)
        });
    }

    /// The reasons and the view's size in pixels a request word holds, the size `None` for zero.
    #[must_use]
    pub fn unpack(word: u64) -> (Self, Option<(u32, u32)>) {
        let half = |shift: u32| u32::try_from((word >> shift) & 0xffff).unwrap_or(0);
        let pixels = (half(32), half(48));
        let reasons = Self::from_bits_truncate(u32::try_from(word & 0xffff_ffff).unwrap_or(0));
        (reasons, Some(pixels).filter(|&(w, h)| w != 0 && h != 0))
    }
}

bitflags! {
    /// `MTLColorWriteMask` wire encoding.
    ///
    /// Metal packs the channels high-to-low: bit 3 = Red, bit 2 = Green,
    /// bit 1 = Blue, bit 0 = Alpha. The PE side produces these bits from
    /// D3D9's inverse layout in `d3d_to_metal_write_mask`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct ColorWriteMask: u32 {
        const ALPHA = 1 << 0;
        const BLUE = 1 << 1;
        const GREEN = 1 << 2;
        const RED = 1 << 3;
        const ALL = Self::RED.bits() | Self::GREEN.bits() | Self::BLUE.bits() | Self::ALPHA.bits();
    }
}

bitflags! {
    /// Attachment shape a clear-quad pipeline must declare to bind against the live render pass.
    ///
    /// `HAS_COLOR` adds the fragment function and the color-attachment pixel
    /// format (from the adjacent `color_format`); `HAS_DEPTH` declares the
    /// depth-attachment pixel format (from `depth_format`) — omit it on a
    /// no-depth pass, since Metal rejects a pipeline that declares a depth
    /// attachment when no depth texture is set; `HAS_STENCIL` promotes the
    /// depth format to the combined depth+stencil variant (and implies a
    /// depth attachment).
    ///
    /// `COLOR_FORMAT_NO_WRITE` declares the color attachment's pixel format
    /// (from `color_format`) with a zero write mask and *no* fragment function:
    /// a depth-only clear-quad that runs in a pass which still has a colour
    /// attachment bound (Metal requires the pipeline's colour format to match
    /// the attachment even when nothing is written). Distinct from `HAS_COLOR`,
    /// which actually writes colour via the fragment function. Mutually
    /// exclusive with `HAS_COLOR`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct ClearQuadFlags: u32 {
        const HAS_COLOR = 1 << 0;
        const HAS_DEPTH = 1 << 1;
        const HAS_STENCIL = 1 << 2;
        const COLOR_FORMAT_NO_WRITE = 1 << 3;
    }
}

/// What a present-bearing submit does about a present still waiting for its drawable.
///
/// Set through `SetPresentWaitPolicyParams` for one queue. `WaitForCommit`
/// is the steady state: the submit waits for the previous present to commit,
/// which is the cadence the display sets and costs no copy. A barrier that
/// must not wait on the display sets `SnapshotPending` around its wait for
/// the submits in flight: a submit parked in its wait wakes and copies the
/// pending present's frame into a slot, and one that reaches the decision
/// meanwhile copies too. A no-present submit copies whatever the policy.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromRepr)]
pub enum PresentWaitPolicy {
    WaitForCommit = 0,
    SnapshotPending = 1,
}

bitflags::bitflags! {
    /// What `SubmitFrame` did about a present still waiting for its drawable.
    ///
    /// Output flags on native `SubmissionOutcome`. `TAKEN`: the submit copied the
    /// pending present's frame into a slot. `SLOT_WAITED`: every slot was
    /// held by a present not yet committed, so the copy first waited for the
    /// oldest one, which is a wait on the display; the PE side counts both,
    /// the second being the tripwire for the ring's size.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct SnapshotFlags: u32 {
        const TAKEN = 1 << 0;
        const SLOT_WAITED = 1 << 1;
    }
}

bitflags::bitflags! {
    /// Presenter switches a queue keeps for its lifetime, from `CreateCommandQueueParams`.
    ///
    /// Diagnostic seams for the test suite; a game runs with none set.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PresentDebugFlags: u32 {
        /// Acquire and present a drawable for a window that reads as occluded.
        ///
        /// `debug.presentOccluded`. Without it a present into a fully covered
        /// or hidden window skips `nextDrawable`, which is every present of a
        /// suite whose windows stay hidden, so nothing that call reaches runs
        /// under the Main Thread Checker there.
        const PRESENT_OCCLUDED = 1 << 0;
    }
}

#[cfg(test)]
mod tests;
