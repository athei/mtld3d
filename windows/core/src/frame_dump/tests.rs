use mtld3d_shared::{
    MetalHandle,
    mtl::{PixelFormat, Swizzle, TextureCreateFlags, TextureUsage},
    mtl_handle::MTLTextureKind,
};

use super::{color_target_label, depth_target_label};
use crate::{
    encoder_data::{DepthBinding, RtBinding, TextureInfo},
    ids::TextureId,
    render_scale::RenderScale,
};

const BACK_BUFFER: (u32, u32) = (800, 600);
/// The surface size the device passes when no depth surface is bound.
const NO_SURFACE: (u32, u32) = (0, 0);

fn texture() -> TextureInfo {
    TextureInfo {
        texture_id: TextureId::new_unique(),
        d3d_format: 21,
        width: 256,
        height: 128,
        depth: 1,
        levels: 1,
        pixel_format: PixelFormat::Bgra8Unorm,
        create_flags: TextureCreateFlags::empty(),
        swizzle: [Swizzle::Blue, Swizzle::Green, Swizzle::Red, Swizzle::One],
        usage_flags: TextureUsage::empty(),
    }
}

/// The device's auto depth-stencil texture.
fn auto_depth() -> MetalHandle<MTLTextureKind> {
    // SAFETY: an opaque test value; the labels only compare and print it.
    unsafe { MetalHandle::new(0x1000) }
}

/// A depth surface the game created with `CreateDepthStencilSurface`.
fn game_depth() -> MetalHandle<MTLTextureKind> {
    // SAFETY: an opaque test value; the labels only compare and print it.
    unsafe { MetalHandle::new(0x2000) }
}

fn back_buffer(width: u32, height: u32) -> RtBinding {
    RtBinding::Backbuffer {
        handle: MetalHandle::NULL,
        msaa: MetalHandle::NULL,
        msaa_srgb: MetalHandle::NULL,
        sample_count: 1,
        width,
        height,
    }
}

#[test]
fn a_device_that_never_rebinds_labels_the_back_buffer_and_the_auto_depth() {
    assert_eq!(color_target_label(None, BACK_BUFFER), "backbuffer 800x600");
    assert_eq!(
        depth_target_label(None, auto_depth(), NO_SURFACE),
        "default"
    );
}

#[test]
fn the_implicit_back_buffer_prints_as_a_bound_one() {
    let bound = back_buffer(BACK_BUFFER.0, BACK_BUFFER.1);
    assert_eq!(
        color_target_label(None, BACK_BUFFER),
        color_target_label(Some(&bound), BACK_BUFFER)
    );
}

#[test]
fn an_explicit_null_depth_bind_labels_none() {
    assert_eq!(
        depth_target_label(Some(&DepthBinding::None), auto_depth(), NO_SURFACE),
        "none"
    );
}

#[test]
fn a_device_without_auto_depth_labels_its_implicit_depth_none() {
    assert_eq!(
        depth_target_label(None, MetalHandle::NULL, NO_SURFACE),
        "none"
    );
}

#[test]
fn the_auto_depth_surface_bound_again_labels_default() {
    let rebound = DepthBinding::Eager(auto_depth(), BACK_BUFFER, RenderScale::IDENTITY);
    assert_eq!(
        depth_target_label(Some(&rebound), auto_depth(), BACK_BUFFER),
        "default"
    );
}

#[test]
fn a_game_created_depth_surface_labels_its_size_and_texture() {
    let surface = DepthBinding::Eager(game_depth(), (1024, 1024), RenderScale::IDENTITY);
    assert_eq!(
        depth_target_label(Some(&surface), auto_depth(), (1024, 1024)),
        "surface 1024x1024 0x2000"
    );
    // Without an auto depth-stencil, no surface is the default one.
    assert_eq!(
        depth_target_label(Some(&surface), MetalHandle::NULL, (1024, 1024)),
        "surface 1024x1024 0x2000"
    );
}

#[test]
fn a_scaled_depth_surface_labels_the_size_the_game_sees() {
    // Rasterized at half scale: the texture is 1280x720, D3D9 reports 2560x1440.
    let half = RenderScale::from_percent(50);
    let reported = (2560, 1440);
    let extent = half.size(reported);
    assert_eq!(extent, (1280, 720));
    let surface = DepthBinding::Eager(game_depth(), extent, half);
    assert_eq!(
        depth_target_label(Some(&surface), auto_depth(), reported),
        "surface 2560x1440 0x2000"
    );
}

#[test]
fn bound_targets_print_their_binding() {
    let info = texture();
    let id = format!("{:?}", info.texture_id);
    let depth_info = texture();
    let depth_id = format!("{:?}", depth_info.texture_id);
    let depth = DepthBinding::Lazy(depth_info, 2, RenderScale::IDENTITY);
    let rt = RtBinding::Texture {
        info,
        has_alpha: true,
        width: 256,
        height: 128,
        slice: 0,
        level: 1,
    };
    let surface = RtBinding::StandaloneColor {
        handle: MetalHandle::NULL,
        srgb: MetalHandle::NULL,
        msaa: MetalHandle::NULL,
        msaa_srgb: MetalHandle::NULL,
        sample_count: 1,
        format: PixelFormat::Bgra8Unorm,
        has_alpha: false,
        width: 512,
        height: 512,
    };

    assert_eq!(
        color_target_label(Some(&back_buffer(1024, 768)), BACK_BUFFER),
        "backbuffer 1024x768"
    );
    assert_eq!(
        color_target_label(Some(&rt), BACK_BUFFER),
        format!("texture {id} Bgra8Unorm 256x128 slice=0 level=1")
    );
    assert_eq!(
        color_target_label(Some(&surface), BACK_BUFFER),
        "surface Bgra8Unorm 512x512"
    );
    assert_eq!(
        depth_target_label(Some(&depth), auto_depth(), (256, 128)),
        format!("{depth_id} level=2")
    );
}
