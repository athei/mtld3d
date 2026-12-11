//! Labels the Ctrl+Shift+P frame dump prints for the bound colour and depth targets.
//!
//! The dump's draw and clear lines name render target 0 and the
//! depth-stencil attachment by the binding the device last sent the encoder.
//! A device that never rebinds a target has no such binding: it draws into
//! the implicit back buffer and its auto depth-stencil surface, and the
//! labels name those.

use mtld3d_shared::{MetalHandle, mtl_handle::MTLTextureKind};

use crate::encoder_data::{DepthBinding, RtBinding};

/// The dump label of render target 0's colour binding.
///
/// `None` is the implicit back buffer, which render target 0 is until
/// `SetRenderTarget` binds it and again after `Reset`; `back_buffer` is its
/// extent. It prints as a bound back buffer does.
#[must_use]
pub fn color_target_label(binding: Option<&RtBinding>, back_buffer: (u32, u32)) -> String {
    let Some(binding) = binding else {
        let (width, height) = back_buffer;
        return format!("backbuffer {width}x{height}");
    };
    match binding {
        RtBinding::Backbuffer { width, height, .. } => format!("backbuffer {width}x{height}"),
        RtBinding::StandaloneColor {
            format,
            width,
            height,
            ..
        } => format!("surface {format:?} {width}x{height}"),
        RtBinding::Texture {
            info,
            width,
            height,
            slice,
            level,
            ..
        } => format!(
            "texture {:?} {:?} {width}x{height} slice={slice} level={level}",
            info.texture_id, info.pixel_format
        ),
    }
}

/// The dump label of the depth-stencil binding.
///
/// `None` is the implicit depth-stencil, in effect until
/// `SetDepthStencilSurface` binds one and again after `Reset`: the device's
/// auto depth-stencil surface when it has one (`auto_depth` is its texture,
/// null without one), and no depth otherwise. `DepthBinding::None` is an
/// explicit `SetDepthStencilSurface(NULL)`.
///
/// The auto depth-stencil prints `default` whether implicit or bound again
/// through the surface `GetDepthStencilSurface` returns, which binds its
/// texture. Any other standalone depth surface prints `surface_size`, the
/// size D3D9 reports for the bound surface (the size the colour labels
/// print), and the handle of its texture, so two of one size stay apart;
/// the handle is the one a `pass-open` trace line prints as `depth=`.
/// `surface_size` is read for no other binding.
#[must_use]
pub fn depth_target_label(
    binding: Option<&DepthBinding>,
    auto_depth: MetalHandle<MTLTextureKind>,
    surface_size: (u32, u32),
) -> String {
    let has_auto_depth = !auto_depth.is_null();
    match binding {
        Some(DepthBinding::Lazy(info, level, _)) => {
            format!("{:?} level={level}", info.texture_id)
        }
        Some(DepthBinding::Eager(handle, ..)) if has_auto_depth && *handle == auto_depth => {
            String::from("default")
        }
        Some(DepthBinding::Eager(handle, ..)) => {
            let (width, height) = surface_size;
            format!("surface {width}x{height} {handle:#x}")
        }
        None if has_auto_depth => String::from("default"),
        Some(DepthBinding::None) | None => String::from("none"),
    }
}

#[cfg(test)]
mod tests;
