//! The D3D11 and D3DKMT values a shared texture is described with.
//!
//! A `D3D9Ex` shared handle is a D3DKMT global handle: a kernel-mode-thunk
//! resource whose private runtime data the creating Direct3D runtime writes
//! and the opening one reads. For a texture that data names D3D11 values.

/// `D3D11_RESOURCE_DIMENSION_TEXTURE2D`.
pub const D3D11_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;

/// The bits of a `D3DKMT_HANDLE` of which a global handle has at least one set.
///
/// An NT handle, which names a resource shared with
/// `D3D11_RESOURCE_MISC_SHARED_NTHANDLE`, has neither.
pub const D3DKMT_GLOBAL_HANDLE_MASK: u32 = 0xc000_0000;
