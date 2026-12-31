//! Canonical shader-source records and lease-bound borrowed views.

use core::ptr::NonNull;

use super::{PsKey, VsKey};
use crate::{
    dxso::{FfPsKey, FfVsFlags, FfVsKey, VariantKey, VsSamplerKinds},
    ids::ProgramId,
    shader_key::input::ShaderInput,
};

bitflags::bitflags! {
    /// Shader constant-file dependencies captured once by the API.
    #[repr(transparent)]
    pub struct ShaderSourceFlags: u8 {
        const RELATIVE = 1;
        const INTEGER = 2;
        const BOOLEAN = 4;
        const BUMP_ENV = 8;
        const LINKED_INPUTS = 16;
    }
}

/// Canonical programmable vertex source, with initialized reserved bytes.
#[repr(C, align(8))]
pub struct ProgrammableVsSource {
    pub vs_id: ProgramId,
    pub max_const_used: u16,
    pub provided_input_mask: u16,
    pub flags: ShaderSourceFlags,
    pub clip_plane_count: u8,
    pub sampler_kinds: VsSamplerKinds,
    pub reserved: [u8; 7],
}

impl ProgrammableVsSource {
    /// This source keyed with the sampler kinds the draw resolved.
    ///
    /// The draw sets [`VsSamplerKinds::lod_table`], which the API leaves
    /// false, and clears the kinds of the slots the shader does not declare.
    #[must_use]
    pub const fn with_sampler_kinds(&self, sampler_kinds: VsSamplerKinds) -> Self {
        Self {
            vs_id: self.vs_id,
            max_const_used: self.max_const_used,
            provided_input_mask: self.provided_input_mask,
            flags: ShaderSourceFlags::from_bits_retain(self.flags.bits()),
            clip_plane_count: self.clip_plane_count,
            sampler_kinds,
            reserved: [0; 7],
        }
    }
    #[must_use]
    pub const fn uses_rel_const(&self) -> bool {
        self.flags.contains(ShaderSourceFlags::RELATIVE)
    }
    #[must_use]
    pub const fn uses_int_const(&self) -> bool {
        self.flags.contains(ShaderSourceFlags::INTEGER)
    }
    #[must_use]
    pub const fn uses_bool_const(&self) -> bool {
        self.flags.contains(ShaderSourceFlags::BOOLEAN)
    }
}

/// Canonical programmable pixel source, with initialized reserved bytes.
#[repr(C, align(8))]
pub struct ProgrammablePsSource {
    pub ps_id: ProgramId,
    pub max_const_used: u16,
    pub flags: ShaderSourceFlags,
    pub color_out_mask: u8,
    pub reserved: [u8; 4],
}

impl ProgrammablePsSource {
    /// Whether the shader reads an input semantic the vertex shader must output by name.
    #[must_use]
    pub const fn reads_linked_inputs(&self) -> bool {
        self.flags.contains(ShaderSourceFlags::LINKED_INPUTS)
    }
    #[must_use]
    pub const fn uses_rel_const(&self) -> bool {
        self.flags.contains(ShaderSourceFlags::RELATIVE)
    }
    #[must_use]
    pub const fn uses_bump_env(&self) -> bool {
        self.flags.contains(ShaderSourceFlags::BUMP_ENV)
    }
    #[must_use]
    pub const fn uses_int_const(&self) -> bool {
        self.flags.contains(ShaderSourceFlags::INTEGER)
    }
    #[must_use]
    pub const fn uses_bool_const(&self) -> bool {
        self.flags.contains(ShaderSourceFlags::BOOLEAN)
    }
}

/// Fixed-function vertex source record, with initialized reserved bytes.
///
/// The API thread sends the key as it built it; the encoder keys the shader
/// by a copy holding the key's canonical form ([`FfVsKey::canonical`]).
#[repr(C, align(8))]
pub struct FixedVsSource {
    pub key: FfVsKey,
    pub max_row_count: u16,
    pub reserved: [u8; 6],
}

impl FixedVsSource {
    /// This source keyed for a draw that rasterizes no points; `None` when the key scales no size.
    ///
    /// `D3DRS_POINTSCALEENABLE` scales the point size the vertex function
    /// writes, and the rasterizer reads that size for point primitives alone,
    /// so a line or triangle draw keys the function without the scale.
    #[must_use]
    pub fn without_point_scale(&self) -> Option<Self> {
        self.key.point_scale().then(|| {
            let mut key = self.key.clone();
            key.flags.remove(FfVsFlags::POINT_SCALE);
            Self {
                key,
                max_row_count: self.max_row_count,
                reserved: [0; 6],
            }
        })
    }
}

/// Fixed-function pixel source record, with initialized reserved bytes.
///
/// The API thread sends the key as it built it, with the stages and constant
/// rows that key reads; the encoder keys the shader by a copy holding the
/// key's canonical form ([`FfPsKey::canonical`]) and the stages and rows it
/// reads.
#[repr(C, align(8))]
pub struct FixedPsSource {
    pub key: FfPsKey,
    pub sampled_stage_mask: u16,
    pub constant_rows: u8,
    /// Whether a stage's `D3DTSS_COLOROP` is a bump-environment operation.
    ///
    /// Set from the raw stage states, so it may hold for a shader that reads
    /// no bump-environment uniform; the draw then binds the uniform unread.
    pub bump_env: bool,
    /// Whether the AIR of the key depends on [`VariantKey::multisampled`].
    ///
    /// The encoder fills it in its copy, as [`crate::dxso::air::limits_colors`]
    /// of the canonical key. The API thread sends `false`.
    pub limits_colors: bool,
    pub reserved: [u8; 1],
}

impl FixedPsSource {
    /// Whether the draw binds the bump-environment uniform for this shader.
    #[must_use]
    pub const fn uses_bump_env(&self) -> bool {
        self.bump_env
    }
}

/// API builder ownership; only the selected canonical record is captured.
pub enum VsSource {
    Programmable(ProgrammableVsSource),
    FixedFunction(FixedVsSource),
}

/// API builder ownership; only the selected canonical record is captured.
pub enum PsSource {
    Programmable(ProgrammablePsSource),
    FixedFunction(FixedPsSource),
}

/// Borrowed source shared between cache probes and draw emission.
///
/// Copy duplicates a reference and tag, never source storage or ownership.
#[derive(Clone, Copy)]
pub enum VsSourceView<'a> {
    Programmable(&'a ProgrammableVsSource),
    FixedFunction(&'a FixedVsSource),
}

/// Borrowed source shared between cache probes and draw emission.
///
/// Copy duplicates a reference and tag, never source storage or ownership.
#[derive(Clone, Copy)]
pub enum PsSourceView<'a> {
    Programmable(&'a ProgrammablePsSource),
    FixedFunction(&'a FixedPsSource),
}

impl VsSource {
    #[must_use]
    pub const fn as_view(&self) -> VsSourceView<'_> {
        match self {
            Self::Programmable(v) => VsSourceView::Programmable(v),
            Self::FixedFunction(v) => VsSourceView::FixedFunction(v),
        }
    }
}
impl PsSource {
    #[must_use]
    pub const fn as_view(&self) -> PsSourceView<'_> {
        match self {
            Self::Programmable(v) => PsSourceView::Programmable(v),
            Self::FixedFunction(v) => PsSourceView::FixedFunction(v),
        }
    }
}

impl VsSourceView<'_> {
    #[must_use]
    pub fn key(self, variant: VariantKey) -> VsKey {
        match self {
            Self::Programmable(v) => VsKey::Programmable {
                vs_id: v.vs_id,
                variant,
                provided_input_mask: v.provided_input_mask,
                clip_plane_count: v.clip_plane_count,
                sampler_kinds: v.sampler_kinds,
            },
            Self::FixedFunction(v) => VsKey::FixedFunction {
                ff: v.key.clone(),
                variant,
            },
        }
    }
    /// What the shader of this source is emitted from, its program by id.
    #[must_use]
    pub fn input(self) -> ShaderInput<ProgramId> {
        match self {
            Self::Programmable(v) => ShaderInput::Vertex {
                program: v.vs_id,
                provided_input_mask: v.provided_input_mask,
                clip_plane_count: v.clip_plane_count,
                sampler_kinds: v.sampler_kinds,
            },
            Self::FixedFunction(v) => ShaderInput::FixedVertex(v.key.clone()),
        }
    }
    #[must_use]
    pub fn disk_key(self) -> u64 {
        self.input().disk_key()
    }
}
impl PsSourceView<'_> {
    #[must_use]
    pub fn key(self, variant: VariantKey) -> PsKey {
        match self {
            Self::Programmable(v) => PsKey::Programmable {
                ps_id: v.ps_id,
                variant,
            },
            Self::FixedFunction(v) => PsKey::FixedFunction {
                ff: v.key.clone(),
                variant,
            },
        }
    }
    /// What the shader of this source is emitted from under `variant`, its program by id.
    #[must_use]
    pub fn input(self, variant: VariantKey) -> ShaderInput<ProgramId> {
        match self {
            Self::Programmable(v) => ShaderInput::Pixel {
                program: v.ps_id,
                variant,
            },
            Self::FixedFunction(v) => ShaderInput::FixedPixel {
                key: v.key.clone(),
                variant,
            },
        }
    }
    #[must_use]
    pub fn disk_key(self, variant: VariantKey) -> u64 {
        self.input(variant).disk_key()
    }
}

/// Lease-bound pointer to one canonical vs source.
///
/// Copy duplicates the token without extending the enclosing frame lease.
#[derive(Clone, Copy)]
pub struct VsSourcePtr {
    pointer: NonNull<u8>,
    fixed: bool,
}
// SAFETY: construction requires immutable retained storage through all consumers.
unsafe impl Send for VsSourcePtr {}
impl VsSourcePtr {
    /// Borrow an API builder's selected record.
    ///
    /// # Safety
    /// Keep the builder immutable and allocated through every token copy.
    #[must_use]
    pub unsafe fn new(pointer: NonNull<VsSource>) -> Self {
        // SAFETY: the caller retains the initialized builder through all consumers.
        let source = unsafe { pointer.as_ref() };
        // SAFETY: its selected record has the same retained lifetime.
        unsafe { Self::from_view(source.as_view()) }
    }
    /// Retain a pointer to a validated canonical source record.
    ///
    /// # Safety
    /// Keep the record immutable and allocated through every token copy.
    #[must_use]
    pub unsafe fn from_view(source: VsSourceView<'_>) -> Self {
        match source {
            VsSourceView::Programmable(value) => Self {
                pointer: NonNull::from(value).cast(),
                fixed: false,
            },
            VsSourceView::FixedFunction(value) => Self {
                pointer: NonNull::from(value).cast(),
                fixed: true,
            },
        }
    }
    #[must_use]
    pub fn as_ref(&self) -> VsSourceView<'_> {
        if self.fixed {
            let pointer = self.pointer.as_ptr() as usize as *const FixedVsSource;
            // SAFETY: construction binds this token to an aligned initialized fixed source.
            VsSourceView::FixedFunction(unsafe { &*pointer })
        } else {
            let pointer = self.pointer.as_ptr() as usize as *const ProgrammableVsSource;
            // SAFETY: construction binds this token to an aligned initialized programmable source.
            VsSourceView::Programmable(unsafe { &*pointer })
        }
    }
}
/// Lease-bound pointer to one canonical ps source.
///
/// Copy duplicates the token without extending the enclosing frame lease.
#[derive(Clone, Copy)]
pub struct PsSourcePtr {
    pointer: NonNull<u8>,
    fixed: bool,
}
// SAFETY: construction requires immutable retained storage through all consumers.
unsafe impl Send for PsSourcePtr {}
impl PsSourcePtr {
    /// Borrow an API builder's selected record.
    ///
    /// # Safety
    /// Keep the builder immutable and allocated through every token copy.
    #[must_use]
    pub unsafe fn new(pointer: NonNull<PsSource>) -> Self {
        // SAFETY: the caller retains the initialized builder through all consumers.
        let source = unsafe { pointer.as_ref() };
        // SAFETY: its selected record has the same retained lifetime.
        unsafe { Self::from_view(source.as_view()) }
    }
    /// Retain a pointer to a validated canonical source record.
    ///
    /// # Safety
    /// Keep the record immutable and allocated through every token copy.
    #[must_use]
    pub unsafe fn from_view(source: PsSourceView<'_>) -> Self {
        match source {
            PsSourceView::Programmable(value) => Self {
                pointer: NonNull::from(value).cast(),
                fixed: false,
            },
            PsSourceView::FixedFunction(value) => Self {
                pointer: NonNull::from(value).cast(),
                fixed: true,
            },
        }
    }
    #[must_use]
    pub fn as_ref(&self) -> PsSourceView<'_> {
        if self.fixed {
            let pointer = self.pointer.as_ptr() as usize as *const FixedPsSource;
            // SAFETY: construction binds this token to an aligned initialized fixed source.
            PsSourceView::FixedFunction(unsafe { &*pointer })
        } else {
            let pointer = self.pointer.as_ptr() as usize as *const ProgrammablePsSource;
            // SAFETY: construction binds this token to an aligned initialized programmable source.
            PsSourceView::Programmable(unsafe { &*pointer })
        }
    }
}
