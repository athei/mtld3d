//! Bound render-target + depth-stencil surfaces owned by `DeviceInner`.
//!
//! Keeps COM `AddRef`/`Release` pairing correct for `SetRenderTarget` and
//! `SetDepthStencilSurface`. Actual pass-break decisions happen on the
//! encoder thread via closures pushed from those handlers; this struct
//! just owns the API-thread-side surface references.

use mtld3d_types::D3D_MAX_SIMULTANEOUS_RENDERTARGETS;

use crate::{
    com_ref::{Bound, CachedComPtr},
    surface::Direct3DSurface9,
    texture::{Direct3DTexture9, TextureInner},
};

/// Number of simultaneous render-target slots a device owns.
pub const RENDER_TARGET_SLOTS: usize = D3D_MAX_SIMULTANEOUS_RENDERTARGETS as usize;

pub struct BoundRt {
    /// Bound render-target slots, index 0 being the one every draw needs.
    ///
    /// Uses the `Bound` ownership marker — swaps bump the wrapper's
    /// `private_refcount` inline. A null entry above slot 0 is an unbound
    /// slot; a null slot 0 means the implicit backbuffer is in effect.
    render_targets: [CachedComPtr<Direct3DSurface9, Bound>; RENDER_TARGET_SLOTS],
    /// Bound depth-stencil slot.
    ///
    /// Same `Bound` semantics as `render_targets` above.
    depth_stencil: CachedComPtr<Direct3DSurface9, Bound>,
}

impl BoundRt {
    pub const fn new() -> Self {
        Self {
            render_targets: [const { CachedComPtr::null() }; RENDER_TARGET_SLOTS],
            depth_stencil: CachedComPtr::null(),
        }
    }

    /// Swap the render target bound at `index`, handling COM ref counts.
    ///
    /// `new` may be null (which disables the slot). A texture level leaving
    /// the slot is stamped as drawn (`stamp_binding_end`).
    pub fn replace_render_target(&mut self, index: usize, new: *mut Direct3DSurface9) {
        stamp_binding_end(self.render_targets[index].raw());
        // SAFETY: `new` came from the IDirect3DDevice9 vtable layer; the
        // caller (the SetRenderTarget thunk) guarantees it is either null
        // or a valid *mut Direct3DSurface9.
        self.render_targets[index] = unsafe { CachedComPtr::adopt(new) };
    }

    /// Swap the bound depth/stencil surface (COM-ref-correct).
    ///
    /// `new` may be null to clear the slot. Tracks the pointer but does not
    /// redirect the actual render pass's depth attachment. A texture level
    /// leaving the slot is stamped as drawn (`stamp_binding_end`).
    pub fn replace_depth_stencil(&mut self, new: *mut Direct3DSurface9) {
        stamp_binding_end(self.depth_stencil.raw());
        // SAFETY: `new` came from the IDirect3DDevice9 vtable layer; same
        // contract as `replace_render_target`.
        self.depth_stencil = unsafe { CachedComPtr::adopt(new) };
    }

    /// Stamp the levels of `texture` bound as an attachment now as drawn up to now.
    ///
    /// For a declined upload's retry about to be weighed: a binding still
    /// open has not been stamped by its end yet, and the passes drawn into
    /// it so far must count ([`TextureInner::note_attachment_drawn`]).
    pub fn stamp_open_bindings(&self, texture: &mut TextureInner) {
        let target = core::ptr::from_ref::<TextureInner>(texture);
        let slots = self
            .render_targets
            .iter()
            .chain(core::iter::once(&self.depth_stencil));
        for slot in slots {
            if let Some((parent, face, level)) = texture_level(slot.raw())
                // SAFETY: `parent` is the live container of a bound surface
                // (`texture_level`); only its `inner` pointer is read.
                && unsafe { &*parent }.inner_ptr() == target
            {
                texture.note_attachment_drawn(face, level);
            }
        }
    }

    /// Release and null every surface slot.
    ///
    /// Used from the device release path and by `Reset`, which leaves render
    /// target 0 on the new backbuffer and every other slot unbound. Each
    /// texture level a slot held is stamped as drawn first (`stamp_binding_end`),
    /// as any binding that ends is; the slot's reference keeps its container
    /// live until it is nulled.
    pub fn teardown(&mut self) {
        for slot in &mut self.render_targets {
            stamp_binding_end(slot.raw());
            *slot = CachedComPtr::null();
        }
        stamp_binding_end(self.depth_stencil.raw());
        self.depth_stencil = CachedComPtr::null();
    }

    /// Currently bound depth-stencil surface, or null when the app has not bound one.
    ///
    /// Null means the device default depth-stencil is in effect. Read on the
    /// API thread to derive the pipeline's depth/stencil formats from the
    /// surface's actual format rather than the device default — the two
    /// diverge when `WoW` renders to a custom-sized RT with its own matching
    /// depth-stencil.
    pub const fn depth_stencil(&self) -> *mut Direct3DSurface9 {
        self.depth_stencil.raw()
    }

    /// Render-target surface bound at `index`, or null when the slot is unbound.
    ///
    /// For slot 0 null means the device default backbuffer is in effect. Read
    /// by `GetRenderTarget` to hand back the *actual* surface instead of
    /// fabricating an empty standalone — fabricating one breaks every
    /// downstream consumer (`StretchRect`, mid-frame readback) that needs a
    /// Metal handle.
    pub const fn render_target(&self, index: usize) -> *mut Direct3DSurface9 {
        self.render_targets[index].raw()
    }
}

/// The container texture, face and level of a bound texture-level surface; `None` for any other.
///
/// The container outlives every reference to its sub-surface, the slot's
/// included, so it is live while the surface is bound.
fn texture_level(surface: *mut Direct3DSurface9) -> Option<(*mut Direct3DTexture9, u32, usize)> {
    // SAFETY: a slot holds null or a live surface it keeps a reference to.
    let surface = unsafe { surface.as_ref() }?;
    let parent = surface.parent_texture();
    (!parent.is_null()).then(|| {
        (
            parent,
            surface.cube_face().unwrap_or(0),
            surface.mip_level() as usize,
        )
    })
}

/// Stamp the texture level a slot held as drawn, as its binding ends.
///
/// A pass draws into a level only while it is bound, so the stamp at the end
/// of the binding is at or after every pass the binding drew. Stamping per
/// binding costs nothing per draw.
fn stamp_binding_end(surface: *mut Direct3DSurface9) {
    if let Some((parent, face, level)) = texture_level(surface) {
        // SAFETY: `parent` is the live container of the surface leaving the
        // slot (`texture_level`), a distinct allocation from the device, and
        // the API call holding the device borrows no texture state.
        unsafe { &mut *parent }
            .inner_mut()
            .note_attachment_drawn(face, level);
    }
}
