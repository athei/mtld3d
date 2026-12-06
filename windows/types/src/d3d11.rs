//! The D3D11, DXGI and D3DKMT values a shared texture is described with.
//!
//! A `D3D9Ex` shared handle is a D3DKMT global handle: a kernel-mode-thunk
//! resource whose private runtime data the creating Direct3D runtime writes
//! and the opening one reads. For a texture that data names D3D11 values.
//! The rest is what a Direct3D 11 device that creates and draws such a
//! texture is called with: its creation values, the descriptions it reads,
//! and the vtable slots of the methods, counted from `QueryInterface` at 0.

use crate::direct3d9::Guid;

/// `D3D11_RESOURCE_DIMENSION_TEXTURE2D`.
pub const D3D11_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;

/// The bits of a `D3DKMT_HANDLE` of which a global handle has at least one set.
///
/// An NT handle, which names a resource shared with
/// `D3D11_RESOURCE_MISC_SHARED_NTHANDLE`, has neither.
pub const D3DKMT_GLOBAL_HANDLE_MASK: u32 = 0xc000_0000;

/// `D3DKMT_CREATEALLOCATIONFLAGS.CreateResource`: the call creates a resource for its allocations.
pub const D3DKMT_CREATEALLOCATION_CREATE_RESOURCE: u32 = 1 << 0;
/// `D3DKMT_CREATEALLOCATIONFLAGS.CreateShared`: the resource gets a global handle.
pub const D3DKMT_CREATEALLOCATION_CREATE_SHARED: u32 = 1 << 1;
/// `D3DKMT_CREATEALLOCATIONFLAGS.ExistingSysMem`: the allocation is over memory the caller owns.
pub const D3DKMT_CREATEALLOCATION_EXISTING_SYS_MEM: u32 = 1 << 5;
/// `D3DKMT_CREATEALLOCATIONFLAGS.StandardAllocation`: the call carries a standard allocation.
pub const D3DKMT_CREATEALLOCATION_STANDARD_ALLOCATION: u32 = 1 << 16;
/// `D3DKMT_STANDARDALLOCATIONTYPE_EXISTINGHEAP`.
pub const D3DKMT_STANDARDALLOCATIONTYPE_EXISTINGHEAP: u32 = 1;

/// `D3D_DRIVER_TYPE_HARDWARE`, the driver type `D3D11CreateDevice` takes for a hardware adapter.
pub const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
/// `D3D11_SDK_VERSION`, the version `D3D11CreateDevice` is called with.
pub const D3D11_SDK_VERSION: u32 = 7;
/// `D3D11_USAGE_DEFAULT`, a resource the GPU reads and writes.
pub const D3D11_USAGE_DEFAULT: u32 = 0;
/// `D3D11_BIND_SHADER_RESOURCE`.
pub const D3D11_BIND_SHADER_RESOURCE: u32 = 0x8;
/// `D3D11_BIND_RENDER_TARGET`.
pub const D3D11_BIND_RENDER_TARGET: u32 = 0x20;
/// `D3D11_RESOURCE_MISC_SHARED`, a resource shared through a global handle.
pub const D3D11_RESOURCE_MISC_SHARED: u32 = 0x2;
/// `D3D11_QUERY_EVENT`, a query whose data turns true once the GPU has finished the work before it.
pub const D3D11_QUERY_EVENT: u32 = 0;
/// `DXGI_FORMAT_B8G8R8A8_UNORM`.
pub const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
/// `DXGI_FORMAT_B8G8R8X8_UNORM`.
pub const DXGI_FORMAT_B8G8R8X8_UNORM: u32 = 88;

/// `IID_IDXGIResource`: `{035F3AB4-482E-4E50-B41F-8A7F8BD8960B}`.
pub const IID_IDXGIRESOURCE: Guid = Guid {
    data1: 0x035F_3AB4,
    data2: 0x482E,
    data3: 0x4E50,
    data4: [0xB4, 0x1F, 0x8A, 0x7F, 0x8B, 0xD8, 0x96, 0x0B],
};

/// `IUnknown::QueryInterface`, slot 0 of every COM interface.
pub const IUNKNOWN_QUERY_INTERFACE_SLOT: usize = 0;
/// `IUnknown::Release`, slot 2 of every COM interface.
pub const IUNKNOWN_RELEASE_SLOT: usize = 2;
/// `ID3D11Device::CreateTexture2D`.
pub const ID3D11DEVICE_CREATE_TEXTURE2D_SLOT: usize = 5;
/// `ID3D11Device::CreateRenderTargetView`.
pub const ID3D11DEVICE_CREATE_RENDER_TARGET_VIEW_SLOT: usize = 9;
/// `ID3D11Device::CreateQuery`.
pub const ID3D11DEVICE_CREATE_QUERY_SLOT: usize = 24;
/// `ID3D11DeviceContext::End`.
pub const ID3D11DEVICECONTEXT_END_SLOT: usize = 28;
/// `ID3D11DeviceContext::GetData`.
pub const ID3D11DEVICECONTEXT_GET_DATA_SLOT: usize = 29;
/// `ID3D11DeviceContext::ClearRenderTargetView`.
pub const ID3D11DEVICECONTEXT_CLEAR_RENDER_TARGET_VIEW_SLOT: usize = 50;
/// `ID3D11DeviceContext::Flush`.
pub const ID3D11DEVICECONTEXT_FLUSH_SLOT: usize = 111;
/// `IDXGIResource::GetSharedHandle`.
pub const IDXGIRESOURCE_GET_SHARED_HANDLE_SLOT: usize = 8;

/// `DXGI_SAMPLE_DESC`.
#[repr(C)]
pub struct DXGI_SAMPLE_DESC {
    pub count: u32,
    pub quality: u32,
}

/// `D3D11_TEXTURE2D_DESC`.
#[repr(C)]
pub struct D3D11_TEXTURE2D_DESC {
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub array_size: u32,
    pub format: u32,
    pub sample_desc: DXGI_SAMPLE_DESC,
    pub usage: u32,
    pub bind_flags: u32,
    pub cpu_access_flags: u32,
    pub misc_flags: u32,
}

/// `D3D11_QUERY_DESC`.
#[repr(C)]
pub struct D3D11_QUERY_DESC {
    pub query: u32,
    pub misc_flags: u32,
}

const _: () = assert!(size_of::<D3D11_TEXTURE2D_DESC>() == 44);
const _: () = assert!(size_of::<D3D11_QUERY_DESC>() == 8);
