//! `CopyRects`: D3D8's one copy between surfaces, which D3D9 split by pool.
//!
//! [`copy_route`] picks the D3D9 call for the two surfaces' pools. A copy out
//! of video memory into a rectangle of system memory reads a render target
//! back through a system-memory surface the size of the source, since D3D9
//! reads a render target back whole, and [`read_back_route`] says how any
//! other video-memory surface gets there: copied (and a multisampled one
//! resolved) into a render target first, or, a texture level of a format no
//! render target takes, locked for reading. A copy from a managed surface
//! into video memory goes through a system-memory surface too, since D3D9
//! uploads only from system memory; a copy between system-memory surfaces
//! locks both. Depth surfaces are refused, as D3D8 refuses them.

use core::ffi::c_void;

use mtld3d_core::d3d8::{CopyRoute, ReadBackRoute, copy_route, read_back_route, rect_span};
use mtld3d_shared::slice_from_caller;
use mtld3d_types::{
    D3D_OK, D3DERR_INVALIDCALL, D3DLOCK_READONLY, D3DLOCKED_RECT, D3DPOOL_DEFAULT,
    D3DPOOL_SYSTEMMEM, D3DRECT, D3DSURFACE_DESC, D3DTEXF_NONE, D3DUSAGE_DEPTHSTENCIL,
    D3DUSAGE_RENDERTARGET, IDirect3DDevice9Vtbl, IDirect3DSurface9Vtbl, POINT,
};

use super::{device_api_lock, inner, surface_desc};
use crate::{LOG_TARGET, api_lock::PrivateInterface, com::release9, resource::inner_of};

/// One rectangle of a copy: where it is in the source, and where it goes in the destination.
struct Piece {
    src: D3DRECT,
    dst: D3DRECT,
}

/// The surface a locked copy reads from, and how it is locked.
struct Source {
    surface: *mut c_void,
    /// The surface's `IMtld3dPrivate`, whose read lock takes a level of any pool and usage.
    ///
    /// None for a surface its own `LockRect` maps.
    private: Option<PrivateInterface>,
}

impl Source {
    /// A surface its own `LockRect` maps.
    const fn plain(surface: *mut c_void) -> Self {
        Self {
            surface,
            private: None,
        }
    }

    /// Lock `rect` of the surface for reading.
    fn lock(&self, locked: &mut D3DLOCKED_RECT, rect: &D3DRECT) -> i32 {
        if let Some(private) = &self.private {
            return private.lock_rect_for_read(locked, rect);
        }
        d9!(
            IDirect3DSurface9Vtbl,
            self.surface,
            lock_rect,
            locked,
            (&raw const *rect).cast(),
            D3DLOCK_READONLY
        )
    }
}

/// The pieces of a `CopyRects` call: each rectangle given, or the whole source.
///
/// A null `points` puts each rectangle at its own place in the destination.
fn pieces(
    src: &D3DSURFACE_DESC,
    rects: *const c_void,
    count: u32,
    points: *const c_void,
) -> Vec<Piece> {
    let whole = D3DRECT {
        x1: 0,
        y1: 0,
        x2: src.width.cast_signed(),
        y2: src.height.cast_signed(),
    };
    if rects.is_null() || count == 0 {
        return vec![Piece {
            src: whole,
            dst: whole,
        }];
    }
    let count = count as usize;
    // SAFETY: per the D3D8 ABI `rects` holds `count` rectangles; no alignment is assumed.
    let rects = unsafe { slice_from_caller(rects.cast::<D3DRECT>(), count) };
    let points = if points.is_null() {
        None
    } else {
        // SAFETY: per the D3D8 ABI a non-null `points` holds one point for each rectangle.
        Some(unsafe { slice_from_caller(points.cast::<POINT>(), count) })
    };
    rects
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let at = points
                .as_ref()
                .and_then(|p| p.get(i))
                .map_or((r.x1, r.y1), |p| (p.x, p.y));
            let dst = D3DRECT {
                x1: at.0,
                y1: at.1,
                x2: at.0 + (r.x2 - r.x1),
                y2: at.1 + (r.y2 - r.y1),
            };
            Piece { src: *r, dst }
        })
        .collect()
}

pub extern "system" fn copy_rects(
    this: *mut c_void,
    src: *mut c_void,
    rects: *const c_void,
    count: u32,
    dst: *mut c_void,
    points: *const c_void,
) -> i32 {
    let _api = device_api_lock(this);
    let (src, dst) = (inner_of(src), inner_of(dst));
    if src.is_null() || dst.is_null() || src == dst {
        return D3DERR_INVALIDCALL;
    }
    let (Some(src_desc), Some(dst_desc)) = (surface_desc(src), surface_desc(dst)) else {
        return D3DERR_INVALIDCALL;
    };
    // D3D8 copies colour data alone: a depth surface on either side is refused.
    if src_desc.format != dst_desc.format
        || (src_desc.usage | dst_desc.usage) & D3DUSAGE_DEPTHSTENCIL != 0
    {
        return D3DERR_INVALIDCALL;
    }
    let pieces = pieces(&src_desc, rects, count, points);
    match copy_route(src_desc.pool, dst_desc.pool) {
        CopyRoute::Upload => each(&pieces, |p| upload(this, src, dst, p)),
        CopyRoute::StagedUpload => staged_upload(this, src, &src_desc, dst, &pieces),
        CopyRoute::Blit => each(&pieces, |p| {
            dev!(
                this,
                stretch_rect,
                src,
                (&raw const p.src).cast(),
                dst,
                (&raw const p.dst).cast(),
                D3DTEXF_NONE
            )
        }),
        CopyRoute::ReadBack => read_back(this, src, &src_desc, dst, &dst_desc, &pieces),
        CopyRoute::Locked => {
            let src = Source::plain(src);
            each(&pieces, |p| copy_locked(&src, dst, src_desc.format, p))
        }
    }
}

/// Copy one piece of system-memory surface `src` into video-memory surface `dst`.
fn upload(this: *mut c_void, src: *mut c_void, dst: *mut c_void, piece: &Piece) -> i32 {
    let point = POINT {
        x: piece.dst.x1,
        y: piece.dst.y1,
    };
    dev!(
        this,
        update_surface,
        src,
        (&raw const piece.src).cast(),
        dst,
        (&raw const point).cast()
    )
}

/// A system-memory surface of `desc`'s size and format, or the failure making it.
fn staging(this: *mut c_void, desc: &D3DSURFACE_DESC) -> Result<*mut c_void, i32> {
    let mut surface: *mut c_void = core::ptr::null_mut();
    let hr = dev!(
        this,
        create_offscreen_plain_surface,
        desc.width,
        desc.height,
        desc.format,
        D3DPOOL_SYSTEMMEM,
        &raw mut surface,
        core::ptr::null_mut()
    );
    if hr == D3D_OK {
        Ok(surface)
    } else {
        log::warn!(target: LOG_TARGET, "CopyRects: no system-memory staging surface ({hr:#x})");
        Err(hr)
    }
}

/// Copy managed surface `src` into video-memory surface `dst`, through a system-memory one.
fn staged_upload(
    this: *mut c_void,
    src: *mut c_void,
    src_desc: &D3DSURFACE_DESC,
    dst: *mut c_void,
    pieces: &[Piece],
) -> i32 {
    let staging = match staging(this, src_desc) {
        Ok(surface) => surface,
        Err(hr) => return hr,
    };
    let src = Source::plain(src);
    let mut hr = each(pieces, |p| {
        let in_place = Piece {
            src: p.src,
            dst: p.src,
        };
        copy_locked(&src, staging, src_desc.format, &in_place)
    });
    if hr == D3D_OK {
        hr = each(pieces, |p| upload(this, staging, dst, p));
    }
    release9(staging);
    hr
}

/// Run `copy` on each piece, stopping at the first that fails.
fn each(pieces: &[Piece], mut copy: impl FnMut(&Piece) -> i32) -> i32 {
    pieces
        .iter()
        .map(&mut copy)
        .find(|&hr| hr != D3D_OK)
        .unwrap_or(D3D_OK)
}

/// Copy video-memory surface `src` into system-memory surface `dst`.
///
/// D3D9's `GetRenderTargetData` reads a whole surface into a system-memory
/// one of the same size, so a copy of the whole of `src` into such a surface
/// goes straight there; any other, a managed `dst` included, goes through a
/// system-memory surface the size of `src`, then piece by piece into `dst`.
/// A source that is no single-sampled render target goes the way
/// [`read_back_route`] says.
fn read_back(
    this: *mut c_void,
    src: *mut c_void,
    src_desc: &D3DSURFACE_DESC,
    dst: *mut c_void,
    dst_desc: &D3DSURFACE_DESC,
    pieces: &[Piece],
) -> i32 {
    match read_back_route(
        src_desc.usage,
        src_desc.multi_sample_type != 0,
        src_desc.format,
    ) {
        ReadBackRoute::RenderTarget => {}
        ReadBackRoute::ThroughRenderTarget => {
            return read_back_resolved(this, src, src_desc, dst, dst_desc, pieces);
        }
        ReadBackRoute::Locked => return read_back_locked(src, src_desc.format, dst, pieces),
    }
    let same_size = src_desc.width == dst_desc.width && src_desc.height == dst_desc.height;
    let whole = matches!(pieces, [p] if p.src.x1 == 0 && p.src.y1 == 0 && p.dst.x1 == 0 && p.dst.y1 == 0
        && p.src.x2.cast_unsigned() == src_desc.width && p.src.y2.cast_unsigned() == src_desc.height);
    if same_size && whole && dst_desc.pool == D3DPOOL_SYSTEMMEM {
        return dev!(this, get_render_target_data, src, dst);
    }
    let staging = match staging(this, src_desc) {
        Ok(surface) => surface,
        Err(hr) => return hr,
    };
    let mut hr = dev!(this, get_render_target_data, src, staging);
    if hr == D3D_OK {
        let staging = Source::plain(staging);
        hr = each(pieces, |p| copy_locked(&staging, dst, src_desc.format, p));
    }
    release9(staging);
    hr
}

/// Copy video-memory texture level `src` of `format` into system-memory surface `dst`, locked.
///
/// The level is locked for reading through `IMtld3dPrivate`, which reads
/// what the GPU wrote back into the texture's staging first. D3D9 locks a
/// DEFAULT-pool level only with `D3DUSAGE_DYNAMIC`, and no render target
/// takes `format`, so neither its `LockRect` nor a render target reads it.
fn read_back_locked(src: *mut c_void, format: u32, dst: *mut c_void, pieces: &[Piece]) -> i32 {
    let source = Source {
        surface: src,
        private: Some(PrivateInterface::query(src)),
    };
    let hr = each(pieces, |p| copy_locked(&source, dst, format, p));
    if hr != D3D_OK {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET,
            "CopyRects: a locked read back of a texture level of format {format:#x} failed ({hr:#x})");
    }
    hr
}

/// Read back video-memory surface `src` through a single-sampled render target.
///
/// `src` is first copied into that target.
///
/// D3D8 reads back any video-memory surface, a multisampled one resolved;
/// D3D9's `GetRenderTargetData` takes only a single-sampled render target,
/// and `StretchRect` copies, and resolves, into one: a multisampled render
/// target, or a level of a texture of a format a render target takes.
fn read_back_resolved(
    this: *mut c_void,
    src: *mut c_void,
    src_desc: &D3DSURFACE_DESC,
    dst: *mut c_void,
    dst_desc: &D3DSURFACE_DESC,
    pieces: &[Piece],
) -> i32 {
    let mut resolved: *mut c_void = core::ptr::null_mut();
    let hr = dev!(
        this,
        create_render_target,
        src_desc.width,
        src_desc.height,
        src_desc.format,
        0,
        0,
        0,
        &raw mut resolved,
        core::ptr::null_mut()
    );
    if hr != D3D_OK {
        log::warn!(target: LOG_TARGET,
            "CopyRects: no render target of format {:#x} to copy a read back through ({hr:#x})",
            src_desc.format);
        return hr;
    }
    let mut hr = dev!(
        this,
        stretch_rect,
        src,
        core::ptr::null(),
        resolved,
        core::ptr::null(),
        D3DTEXF_NONE
    );
    if hr == D3D_OK {
        let resolved_desc = D3DSURFACE_DESC {
            format: src_desc.format,
            resource_type: src_desc.resource_type,
            usage: D3DUSAGE_RENDERTARGET,
            pool: D3DPOOL_DEFAULT,
            multi_sample_type: 0,
            multi_sample_quality: 0,
            width: src_desc.width,
            height: src_desc.height,
        };
        hr = read_back(this, resolved, &resolved_desc, dst, dst_desc, pieces);
    }
    release9(resolved);
    hr
}

/// Copy one piece from `src` into lockable surface `dst`, both of `format`, row by row.
fn copy_locked(src: &Source, dst: *mut c_void, format: u32, piece: &Piece) -> i32 {
    let width = (piece.src.x2 - piece.src.x1).cast_unsigned();
    let height = (piece.src.y2 - piece.src.y1).cast_unsigned();
    let Some((row_bytes, rows)) = rect_span(format, width, height) else {
        return D3DERR_INVALIDCALL;
    };
    let mut from = D3DLOCKED_RECT {
        pitch: 0,
        bits: core::ptr::null_mut(),
    };
    let hr = src.lock(&mut from, &piece.src);
    if hr != D3D_OK {
        return hr;
    }
    let mut to = D3DLOCKED_RECT {
        pitch: 0,
        bits: core::ptr::null_mut(),
    };
    let hr = d9!(
        IDirect3DSurface9Vtbl,
        dst,
        lock_rect,
        &raw mut to,
        (&raw const piece.dst).cast(),
        0
    );
    if hr == D3D_OK {
        let (from_pitch, to_pitch) = (from.pitch as isize, to.pitch as isize);
        for row in 0..rows.cast_signed() {
            let from_row = from.bits.cast::<u8>().wrapping_offset(row * from_pitch);
            let to_row = to.bits.cast::<u8>().wrapping_offset(row * to_pitch);
            // SAFETY: both locks map `rows` rows of at least `row_bytes`
            // bytes, `pitch` apart, starting at `bits`; the two surfaces are
            // distinct, so the rows do not overlap.
            unsafe { core::ptr::copy_nonoverlapping(from_row, to_row, row_bytes) };
        }
        d9!(IDirect3DSurface9Vtbl, dst, unlock_rect);
    }
    d9!(IDirect3DSurface9Vtbl, src.surface, unlock_rect);
    hr
}
