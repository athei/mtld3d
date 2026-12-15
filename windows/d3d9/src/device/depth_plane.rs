//! When a pass draws into the depth plane instead of the depth surface the application bound.
//!
//! `mtld3d_core::depth_plane` says what the plane is and builds its transfers.
//! The device decides here when a span opens (a draw that reads or writes
//! depth or stencil, as `draw_reads_or_writes` says, or a depth or stencil
//! clear, about to open a pass through an unscaled render target 0 over a
//! scaled depth surface) and when it closes (render target 0 or the depth
//! binding changes, a `StretchRect` or a RESZ resolve reads or writes a depth
//! surface, the frame is submitted, `Reset`, release), allocates and retires
//! the plane, and records the transfers and the depth bindings into the frame.
//! The saved bindings keep naming the surface the application bound, so a
//! fresh frame starts on it and opens a span of its own when its first pass
//! needs one.
//!
//! What the bound targets pair as is classified once and kept on the plane's
//! state. Every writer of what the classification reads forgets it:
//! `bound_rt_mut` (render targets, the depth binding and both teardowns; the
//! explicit-unbind flag is written only beside one of its calls), the setters
//! of the implicit depth surface's handle and format and of the back buffer's
//! size and sample count, `Reset` and release (which take the plane) and a
//! dropped frame (which abandons the span). The back buffer's scale, which
//! the implicit surfaces share, changes only where its size is set
//! (`set_backbuffer_dims`), so that setter covers it. A surface's own extent,
//! scale, format and sample count are fixed while it is bound.

use mtld3d_core::{
    depth_plane::{DepthSurface, DepthTexture, Pairing, PassTargets, pairing},
    depth_stencil_state::draw_reads_or_writes,
    format::{is_null_render_target, map_d3d_depth_format},
    render_scale::RenderScale,
};
use mtld3d_shared::{CreateDepthTextureParams, MetalHandle, mtl_handle::MTLTextureKind};

use super::{
    BindDepthOpFlags, DepthBinding, DeviceFlags, DeviceInner, LOG_TARGET, ResolveDepthSurfaceOp,
    SnapshotDirty,
};
use crate::unix_call::unix_call;

impl DeviceInner {
    /// Open a span ahead of a draw whose targets or render states changed, if the draw needs one.
    ///
    /// A device whose back buffer was never scaled has no scaled surface, so
    /// no pass is mixed; once one was, a surface may keep a scale the back
    /// buffer no longer has (`DeviceFlags::SCALED_SURFACES`), so the gate is
    /// that flag rather than the current scale. A draw over targets on one
    /// grid stops at the kept classification, so either pays the tests here
    /// and no call.
    #[inline]
    pub fn open_depth_span_for_draw(&mut self) {
        if !self.flags.contains(DeviceFlags::SCALED_SURFACES) || self.depth_plane.rules_out_span() {
            return;
        }
        self.open_depth_span_for_mixed_draw();
    }

    /// Open a span ahead of a depth or stencil clear, if its pass is mixed.
    ///
    /// The transfer into the plane and the plane's bind go into the frame
    /// before the clear, so its pass opens on the plane. Gated like
    /// [`Self::open_depth_span_for_draw`].
    pub fn open_depth_span(&mut self) {
        if !self.flags.contains(DeviceFlags::SCALED_SURFACES)
            || self.depth_plane.rules_out_span()
            || self.classified_mixed_targets().is_none()
        {
            return;
        }
        self.open_span_over_mixed_targets();
    }

    /// The draw half of [`Self::open_depth_span_for_draw`] over targets that may be mixed.
    ///
    /// Over mixed targets a draw that neither reads nor writes depth or
    /// stencil leaves the depth surface as it is, so it opens nothing; the
    /// draw after it that does opens the span. Kept out of line, so the draw
    /// path carries only the tests of its caller; a device with no scaled
    /// surface and targets on one grid never reach it.
    #[inline(never)]
    fn open_depth_span_for_mixed_draw(&mut self) {
        let Some(has_stencil) = self.classified_mixed_targets() else {
            return;
        };
        if draw_reads_or_writes(self.render_states(), has_stencil) {
            self.open_span_over_mixed_targets();
        }
    }

    /// Whether the bound targets are mixed, and then whether the depth surface has a stencil plane.
    ///
    /// Classifies them when nothing is kept since they last changed.
    fn classified_mixed_targets(&mut self) -> Option<bool> {
        if !self.depth_plane.targets_known() {
            let mixed = self.mixed_depth_surface();
            self.depth_plane.note_targets(mixed.as_ref());
        }
        self.depth_plane.mixed_has_stencil()
    }

    /// Open a span over the targets classified as mixed: transfer in, then bind the plane.
    ///
    /// A plane that cannot be allocated leaves the pass on the surface, as
    /// without one, warned once, and the targets count as on one grid until
    /// one of them changes. So do targets kept as mixed that no longer pair
    /// as a pass the plane serves when read here, which means a writer of
    /// what the classification reads did not forget it.
    fn open_span_over_mixed_targets(&mut self) {
        let Some(surface) = self.mixed_depth_surface() else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "depth plane: targets kept as mixed no longer pair as a pass the plane serves \
                 when a span opens → the pass draws into the depth surface"
            );
            self.depth_plane.note_targets(None);
            return;
        };
        let Some(plane) = self
            .depth_plane
            .plane_for(&surface)
            .or_else(|| self.allocate_depth_plane(&surface))
        else {
            self.depth_plane.note_targets(None);
            return;
        };
        let logical_size = surface.logical_size;
        let has_stencil = surface.has_stencil();
        let Some(transfer) = self.depth_plane.open(surface) else {
            let (width, height) = logical_size;
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "depth plane: no span opened over a {width}x{height} depth surface whose plane is \
                 allocated (a span is open, or the plane's key differs) → the pass draws into \
                 the depth surface"
            );
            return;
        };
        if self.frame_dump.active {
            self.frame_dump_event("depth plane: span opened");
        }
        self.push_control(ResolveDepthSurfaceOp { transfer });
        // The plane stands in for the surface only until the span closes and
        // carries it back, so it is never discarded at `Present`.
        let mut flags = BindDepthOpFlags::empty();
        flags.set(BindDepthOpFlags::HAS_STENCIL, has_stencil);
        self.push_depth_binding_op(
            DepthBinding::Eager(plane, logical_size, RenderScale::IDENTITY),
            flags,
            1,
        );
    }

    /// Close the open span: carry the plane back into its surface and bind the surface again.
    ///
    /// Called before anything replaces render target 0 or the depth binding,
    /// before a `StretchRect` that copies a depth surface or a RESZ resolve,
    /// and before every submission. The next draw re-reads its targets, so it
    /// opens a span again when its pass needs one.
    pub fn close_depth_span(&mut self) {
        let Some((transfer, surface)) = self.depth_plane.close() else {
            return;
        };
        if self.frame_dump.active {
            self.frame_dump_event("depth plane: span closed");
        }
        self.push_control(ResolveDepthSurfaceOp { transfer });
        // The binding `SetDepthStencilSurface` made for the surface, sampleable
        // and discard flags included: the surface is still the bound one.
        let mut flags = BindDepthOpFlags::empty();
        flags.set(BindDepthOpFlags::HAS_STENCIL, surface.has_stencil());
        flags.set(BindDepthOpFlags::SAMPLEABLE, surface.is_sampleable());
        flags.set(
            BindDepthOpFlags::DISCARD,
            self.depth_stencil_created_with_discard(),
        );
        self.push_depth_binding_op(surface.binding(), flags, 1);
        self.mark_snapshot_dirty(SnapshotDirty::RT_DS);
    }

    /// Close the open span and retire the plane, for `Reset` and the device's release.
    pub fn release_depth_plane(&mut self) {
        self.close_depth_span();
        if let Some(plane) = self.depth_plane.take_plane() {
            self.retire_depth_target(plane);
        }
    }

    /// Forget the open span of a frame that is dropped whole, which carries nothing back.
    pub const fn abandon_depth_span(&mut self) {
        self.depth_plane.abandon_span();
    }

    /// The depth surface a pass would pair with an unscaled render target 0 on another grid.
    ///
    /// `None` for every pairing on one grid. The transfer addresses one 2D
    /// slice and cannot write a multisampled surface, so a face of a cube
    /// depth texture and a multisampled surface keep the pass on one grid, as
    /// does a scaled render target 0 over a depth surface at another scale
    /// (unscaled, or scaled for another back-buffer size), which has no plane
    /// at all; each is warned once. Only a device with
    /// `DeviceFlags::SCALED_SURFACES` set reaches this.
    fn mixed_depth_surface(&self) -> Option<DepthSurface> {
        let rt0 = self.bound_rt.render_target(0);
        let (rt0_scale, rt0_is_null, rt0_samples) = if rt0.is_null() {
            (self.render_scale, false, self.backbuffer_sample_count)
        } else {
            // SAFETY: a bound render target is kept live by its binding.
            let rt0 = unsafe { &*rt0 };
            (
                rt0.reported_extent().1,
                is_null_render_target(rt0.reported_format()),
                rt0.multi_sample().sample_count,
            )
        };
        let depth = self.bound_rt.depth_stencil();
        let (surface, cube_face, depth_samples) = if depth.is_null() {
            if self.flags.contains(DeviceFlags::DEPTH_EXPLICITLY_UNBOUND)
                || self.depth_stencil_handle.is_null()
            {
                return None;
            }
            let logical_size = (self.backbuffer_width, self.backbuffer_height);
            let scale = self.render_scale;
            (
                DepthSurface {
                    texture: DepthTexture::Surface(self.depth_stencil_handle),
                    texture_size: scale.size(logical_size),
                    logical_size,
                    format: map_d3d_depth_format(self.depth_stencil_format)?,
                    scale,
                },
                false,
                self.backbuffer_sample_count,
            )
        } else {
            // SAFETY: a bound depth surface is kept live by its binding.
            let depth = unsafe { &*depth };
            let (logical_size, scale) = depth.reported_extent();
            // A level of a depth texture is named by the texture's info, and
            // its Metal extent is the Metal level's, as its binding takes it.
            let (texture, texture_size) = depth.depth_texture_info().map_or_else(
                || {
                    (
                        DepthTexture::Surface(depth.metal_depth_handle()),
                        scale.size(logical_size),
                    )
                },
                |info| {
                    let level = info.rasterized_level(depth.mip_level());
                    let size = ((info.width >> level).max(1), (info.height >> level).max(1));
                    (DepthTexture::Level(info, depth.mip_level()), size)
                },
            );
            (
                DepthSurface {
                    texture,
                    texture_size,
                    logical_size,
                    format: map_d3d_depth_format(depth.depth_attachment_format())?,
                    scale,
                },
                depth.cube_face().is_some(),
                depth.multi_sample().sample_count,
            )
        };
        let targets = PassTargets {
            rt0_scale,
            rt0_is_null,
            rt0_samples,
            depth_scale: surface.scale,
            depth_samples,
        };
        match pairing(&targets) {
            Pairing::Shared => None,
            Pairing::Mixed if cube_face => {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "a pass through an unscaled render target over a face of a scaled cube depth \
                     texture draws into the texture's scaled grid: its depth lands off the \
                     reported pixels"
                );
                None
            }
            Pairing::Mixed => match surface.texture {
                DepthTexture::Surface(handle) if handle.is_null() => None,
                DepthTexture::Surface(_) | DepthTexture::Level(..) => Some(surface),
            },
            Pairing::MixedMultisampled => {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "a pass through an unscaled render target over a scaled multisampled depth \
                     surface draws into the surface's scaled grid: its depth lands off the \
                     reported pixels"
                );
                None
            }
            Pairing::Unserved => {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "a pass through a scaled render target over a depth surface at another scale \
                     (unscaled, or scaled for another back-buffer size) draws into the surface on \
                     the target's grid: its depth lands off the reported pixels"
                );
                None
            }
        }
    }

    /// Allocate a plane for `surface`, retiring the one of another size or format it replaces.
    ///
    /// A refusal is remembered, so the next draws and clears over the same
    /// size and format do not ask again.
    fn allocate_depth_plane(
        &mut self,
        surface: &DepthSurface,
    ) -> Option<MetalHandle<MTLTextureKind>> {
        if self.depth_plane.refused_for(surface) {
            return None;
        }
        let (width, height) = surface.logical_size;
        let mut params = CreateDepthTextureParams {
            device_handle: self.device_handle,
            width,
            height,
            pixel_format: surface.format,
            sample_count: 1,
            texture_handle: MetalHandle::NULL,
        };
        let status = unix_call(&mut params);
        if status != 0 || params.texture_handle.is_null() {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "depth plane: CreateDepthTexture({width}x{height}) failed (status={status:#x}) → \
                 the pass draws into the scaled depth surface"
            );
            self.depth_plane.note_refused(surface);
            return None;
        }
        if let Some(replaced) = self
            .depth_plane
            .replace_plane(params.texture_handle, surface)
        {
            self.retire_depth_target(replaced);
        }
        Some(params.texture_handle)
    }
}
