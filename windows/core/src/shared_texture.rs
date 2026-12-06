//! Shared `D3DPOOL_DEFAULT` textures: what may be opened, and the record a handle names.
//!
//! An extended device shares a texture with the Direct3D runtimes of the
//! process through the `pSharedHandle` of `CreateTexture` and
//! `CreateOffscreenPlainSurface`: a non-null `*pSharedHandle` is the handle of
//! the texture to open, and a null one asks for a new shared texture, whose
//! handle the create writes there. The handle is a D3DKMT global handle whose
//! private runtime data is a [`SharedTextureRecord`]: the 112-byte private
//! runtime data the D3DKMT resource of a `D3D11_RESOURCE_MISC_SHARED` texture
//! carries, holding the D3D11 description of the texture and the resource
//! name of a Mach port through which the Metal texture behind it is opened:
//! the port's own bootstrap service name, or a broker-form name the port is
//! requested under. A texture this layer creates writes the record
//! [`export_record`] builds, in the broker form.
//!
//! This module is the part of that with no platform call in it: which shapes
//! share, how a handle value is read, the record's bytes, and what a failed
//! read of the record answers. The D3DKMT calls are `d3d9.dll`'s and the Mach
//! and Metal calls `mtld3d.so`'s.

use core::fmt;

use mtld3d_shared::SHARED_TEXTURE_NAME_LEN;
use mtld3d_types::{
    D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_DIMENSION_TEXTURE2D,
    D3D11_RESOURCE_MISC_SHARED, D3D11_USAGE_DEFAULT, D3DERR_INVALIDCALL, D3DERR_NOTAVAILABLE,
    D3DFMT_A8R8G8B8, D3DFMT_X8R8G8B8, D3DKMT_GLOBAL_HANDLE_MASK, D3DUSAGE_RENDERTARGET,
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM,
};

/// Bytes of a record: the name, two of padding, the dimension, twelve words, a mutex.
pub const RECORD_LEN: usize = 112;

/// Byte offset of the resource dimension in a record.
const DIMENSION_OFFSET: usize = 56;
/// Byte offset of the description words in a record.
const DESC_OFFSET: usize = 60;
/// The 32-bit words of a `D3D11_TEXTURE2D_DESC1`, the description a record carries.
const DESC_WORDS: usize = 12;
/// Byte offset of the keyed-mutex handle in a record.
const MUTEX_OFFSET: usize = 108;

const _: () = assert!(SHARED_TEXTURE_NAME_LEN + 2 == DIMENSION_OFFSET);
const _: () = assert!(DIMENSION_OFFSET + 4 == DESC_OFFSET);
const _: () = assert!(DESC_OFFSET + DESC_WORDS * 4 == MUTEX_OFFSET);
const _: () = assert!(MUTEX_OFFSET + 4 == RECORD_LEN);
const _: () = assert!(desc_word::MISC_FLAGS < DESC_WORDS);

/// Why a texture of a create's shape is not shared.
///
/// An open of a texture of such a shape is refused; a create that asks for a
/// new shared texture of it makes the texture unshared.
#[derive(Debug, PartialEq, Eq)]
pub enum ShapeRefusal {
    /// More or fewer than one level, a runtime-generated chain included.
    Levels,
    /// A usage other than none or `D3DUSAGE_RENDERTARGET`.
    Usage,
    /// A format the two runtimes do not both map to one Metal format.
    Format,
}

impl ShapeRefusal {
    /// The reason, for the line that reports the refusal.
    #[must_use]
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::Levels => "a shared texture has exactly one level",
            Self::Usage => "a shared texture takes no usage but D3DUSAGE_RENDERTARGET",
            Self::Format => "only A8R8G8B8 and X8R8G8B8 textures are shared",
        }
    }

    /// A value distinct for each refusal, for the key of the line that reports it once.
    #[must_use]
    pub const fn key(&self) -> u64 {
        match self {
            Self::Levels => 1,
            Self::Usage => 2,
            Self::Format => 3,
        }
    }
}

/// Why the record behind a shared handle could not be read.
///
/// `status` is the `NTSTATUS` of the failure: the failed D3DKMT call's under Wine.
#[derive(Debug, PartialEq, Eq)]
pub enum RecordReadError {
    /// No D3DKMT device could be created to query the resource with.
    NoDevice { status: i32 },
    /// No resource answers to the handle.
    NoResource { status: i32 },
    /// The resource carries `len` bytes of runtime data, which is no record of this layout.
    ForeignRecord { len: u32 },
    /// The resource exists but opening it to read its runtime data failed.
    OpenFailed { status: i32 },
}

impl RecordReadError {
    /// The HRESULT the create answers with.
    ///
    /// A handle that names nothing, or a resource that cannot be opened, is
    /// the application's error. A machine that offers no D3DKMT device, or a
    /// resource another kind of runtime shared, is one the layer cannot open.
    #[must_use]
    pub const fn hresult(&self) -> i32 {
        match self {
            Self::NoDevice { .. } | Self::ForeignRecord { .. } => D3DERR_NOTAVAILABLE,
            Self::NoResource { .. } | Self::OpenFailed { .. } => D3DERR_INVALIDCALL,
        }
    }

    /// A short account of the failure for the create's log line.
    #[must_use]
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::NoDevice { .. } => "no D3DKMT device to query the shared resource with",
            Self::NoResource { .. } => "the handle names no shared resource",
            Self::ForeignRecord { .. } => {
                "the shared resource carries no texture record of the Direct3D 11 runtime"
            }
            Self::OpenFailed { .. } => "the shared resource could not be opened",
        }
    }

    /// A value distinct for each kind of failure, for the key of the line that reports it once.
    #[must_use]
    pub const fn key(&self) -> u64 {
        match self {
            Self::NoDevice { .. } => 1,
            Self::NoResource { .. } => 2,
            Self::ForeignRecord { .. } => 3,
            Self::OpenFailed { .. } => 4,
        }
    }
}

impl fmt::Display for RecordReadError {
    /// The reason, then the status or the runtime-data size the failed call reported.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDevice { status }
            | Self::NoResource { status }
            | Self::OpenFailed { status } => {
                write!(f, "{} (status {status:#x})", self.reason())
            }
            Self::ForeignRecord { len } => {
                write!(f, "{} ({len} bytes of runtime data)", self.reason())
            }
        }
    }
}

/// Why the D3DKMT resource of a texture this layer shares could not be created.
///
/// `status` is the `NTSTATUS` of the failed D3DKMT call.
#[derive(Debug, PartialEq, Eq)]
pub enum ShareCreateError {
    /// No D3DKMT device could be created to create the resource on.
    NoDevice { status: i32 },
    /// `D3DKMTCreateAllocation2` refused the shared resource.
    CreateFailed { status: i32 },
}

impl fmt::Display for ShareCreateError {
    /// The failed step and the status it reported.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDevice { status } => write!(
                f,
                "no D3DKMT device to create the shared resource on (status {status:#x})"
            ),
            Self::CreateFailed { status } => write!(
                f,
                "D3DKMTCreateAllocation2 created no shared resource (status {status:#x})"
            ),
        }
    }
}

/// Why a texture of this shape is not shared, `None` when it is.
///
/// A shared texture is one level of a colour format both runtimes store as
/// the same Metal format, drawn into by one of them and sampled by the other:
/// no mip chain, no depth, and none of the usages that make a texture
/// lockable or have the runtime write it.
#[must_use]
pub const fn shape_refusal(levels: u32, usage: u32, d3d_format: u32) -> Option<ShapeRefusal> {
    if levels != 1 {
        Some(ShapeRefusal::Levels)
    } else if usage & !D3DUSAGE_RENDERTARGET != 0 {
        Some(ShapeRefusal::Usage)
    } else if !shares_format(d3d_format) {
        Some(ShapeRefusal::Format)
    } else {
        None
    }
}

/// The record of a texture this layer shares, `None` for a format no texture is shared in.
///
/// `name` is the NUL-terminated name of the Metal texture's port. The
/// description is the one a Direct3D 11 runtime gives a shared render target
/// it samples: one level, one slice, one sample, `D3D11_USAGE_DEFAULT`,
/// shader-resource and render-target binding, `D3D11_RESOURCE_MISC_SHARED`,
/// in the DXGI format of the D3D9 one, and no keyed mutex.
#[must_use]
pub fn export_record(
    name: &[u8; SHARED_TEXTURE_NAME_LEN],
    width: u32,
    height: u32,
    d3d_format: u32,
) -> Option<[u8; RECORD_LEN]> {
    let format = match d3d_format {
        D3DFMT_A8R8G8B8 => DXGI_FORMAT_B8G8R8A8_UNORM,
        D3DFMT_X8R8G8B8 => DXGI_FORMAT_B8G8R8X8_UNORM,
        _ => return None,
    };
    let mut desc = [0u32; DESC_WORDS];
    desc[desc_word::WIDTH] = width;
    desc[desc_word::HEIGHT] = height;
    desc[desc_word::MIP_LEVELS] = 1;
    desc[desc_word::ARRAY_SIZE] = 1;
    desc[desc_word::FORMAT] = format;
    desc[desc_word::SAMPLE_COUNT] = 1;
    desc[desc_word::USAGE] = D3D11_USAGE_DEFAULT;
    desc[desc_word::BIND_FLAGS] = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    desc[desc_word::MISC_FLAGS] = D3D11_RESOURCE_MISC_SHARED;
    let mut bytes = [0u8; RECORD_LEN];
    bytes[..SHARED_TEXTURE_NAME_LEN].copy_from_slice(name);
    put_word(
        &mut bytes,
        DIMENSION_OFFSET,
        D3D11_RESOURCE_DIMENSION_TEXTURE2D,
    );
    for (index, value) in desc.into_iter().enumerate() {
        put_word(&mut bytes, DESC_OFFSET + index * 4, value);
    }
    Some(bytes)
}

/// The D3DKMT global handle a non-null `*pSharedHandle` holds, `None` when it holds none.
///
/// A global handle is a 32-bit value with one of its two top bits set. A
/// wider value, or one with both clear, is an NT handle or no handle at all,
/// neither of which D3D9 opens.
#[must_use]
pub fn global_handle(slot: usize) -> Option<u32> {
    let handle = u32::try_from(slot).ok()?;
    (handle & D3DKMT_GLOBAL_HANDLE_MASK != 0).then_some(handle)
}

/// The private runtime data of the D3DKMT resource behind a shared texture's handle.
///
/// On the wire it is [`RECORD_LEN`] bytes: the NUL-terminated service name in
/// [`SHARED_TEXTURE_NAME_LEN`] bytes, two bytes of padding, the
/// `D3D11_RESOURCE_DIMENSION`, the twelve 32-bit words of a
/// `D3D11_TEXTURE2D_DESC1` and the handle of a keyed mutex, all little-endian.
#[derive(Debug, PartialEq, Eq)]
pub struct SharedTextureRecord {
    service_name: [u8; SHARED_TEXTURE_NAME_LEN],
    dimension: u32,
    width: u32,
    height: u32,
    mip_levels: u32,
    array_size: u32,
    format: u32,
    sample_count: u32,
    bind_flags: u32,
    misc_flags: u32,
    keyed_mutex: u32,
}

impl SharedTextureRecord {
    /// Read a record from the runtime data of a queried resource.
    #[must_use]
    pub fn from_bytes(bytes: &[u8; RECORD_LEN]) -> Self {
        let mut service_name = [0; SHARED_TEXTURE_NAME_LEN];
        service_name.copy_from_slice(&bytes[..SHARED_TEXTURE_NAME_LEN]);
        let desc = |index: usize| word(bytes, DESC_OFFSET + index * 4);
        Self {
            service_name,
            dimension: word(bytes, DIMENSION_OFFSET),
            width: desc(desc_word::WIDTH),
            height: desc(desc_word::HEIGHT),
            mip_levels: desc(desc_word::MIP_LEVELS),
            array_size: desc(desc_word::ARRAY_SIZE),
            format: desc(desc_word::FORMAT),
            sample_count: desc(desc_word::SAMPLE_COUNT),
            bind_flags: desc(desc_word::BIND_FLAGS),
            misc_flags: desc(desc_word::MISC_FLAGS),
            keyed_mutex: word(bytes, MUTEX_OFFSET),
        }
    }

    /// Whether the record describes the single-sample 2D texture of this extent a create asks for.
    ///
    /// The format is not judged here: the Metal texture behind the record is
    /// checked against the Metal format of the D3D9 one when it is opened,
    /// which also covers the typeless formats a D3D11 texture can have.
    #[must_use]
    pub const fn describes_texture(&self, width: u32, height: u32) -> bool {
        self.dimension == D3D11_RESOURCE_DIMENSION_TEXTURE2D
            && self.width == width
            && self.height == height
            && self.array_size == 1
            && self.sample_count <= 1
    }

    /// The NUL-terminated resource name of the texture's Mach port, in either form.
    #[must_use]
    pub const fn service_name(&self) -> &[u8; SHARED_TEXTURE_NAME_LEN] {
        &self.service_name
    }

    /// The `D3D11_RESOURCE_DIMENSION` of the resource.
    #[must_use]
    pub const fn dimension(&self) -> u32 {
        self.dimension
    }

    /// Width and height of the top level.
    #[must_use]
    pub const fn extent(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Mip level count of the resource.
    #[must_use]
    pub const fn mip_levels(&self) -> u32 {
        self.mip_levels
    }

    /// Array size of the resource.
    #[must_use]
    pub const fn array_size(&self) -> u32 {
        self.array_size
    }

    /// The `DXGI_FORMAT` of the resource.
    #[must_use]
    pub const fn format(&self) -> u32 {
        self.format
    }

    /// Samples per texel.
    #[must_use]
    pub const fn sample_count(&self) -> u32 {
        self.sample_count
    }

    /// The `D3D11_BIND_FLAG` bits of the resource.
    #[must_use]
    pub const fn bind_flags(&self) -> u32 {
        self.bind_flags
    }

    /// The `D3D11_RESOURCE_MISC_FLAG` bits of the resource.
    #[must_use]
    pub const fn misc_flags(&self) -> u32 {
        self.misc_flags
    }

    /// The handle of the keyed mutex guarding the texture, 0 when it has none.
    #[must_use]
    pub const fn keyed_mutex(&self) -> u32 {
        self.keyed_mutex
    }
}

/// Whether a texture of this D3D9 format opens a shared one.
///
/// The two formats both runtimes store as `MTLPixelFormatBGRA8Unorm`, which
/// Direct3D 11 names `DXGI_FORMAT_B8G8R8A8_UNORM` and `B8G8R8X8_UNORM`.
const fn shares_format(d3d_format: u32) -> bool {
    matches!(d3d_format, D3DFMT_A8R8G8B8 | D3DFMT_X8R8G8B8)
}

/// Indices of the description words a record carries, in a `D3D11_TEXTURE2D_DESC1`.
mod desc_word {
    pub const WIDTH: usize = 0;
    pub const HEIGHT: usize = 1;
    pub const MIP_LEVELS: usize = 2;
    pub const ARRAY_SIZE: usize = 3;
    pub const FORMAT: usize = 4;
    pub const SAMPLE_COUNT: usize = 5;
    pub const USAGE: usize = 7;
    pub const BIND_FLAGS: usize = 8;
    pub const MISC_FLAGS: usize = 10;
}

fn word(bytes: &[u8; RECORD_LEN], offset: usize) -> u32 {
    let mut raw = [0; 4];
    raw.copy_from_slice(&bytes[offset..offset + 4]);
    u32::from_le_bytes(raw)
}

fn put_word(bytes: &mut [u8; RECORD_LEN], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests;
