use mtld3d_shared::{
    MetalHandle,
    mtl::{PixelFormat, Swizzle, TextureCreateFlags, TextureUsage},
};

use super::{color_target_label, depth_target_label};
use crate::{
    encoder_data::{DepthBinding, RtBinding, TextureInfo},
    ids::TextureId,
    render_scale::RenderScale,
};

const BACK_BUFFER: (u32, u32) = (800, 600);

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
    assert_eq!(depth_target_label(None, true), "default");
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
    assert_eq!(depth_target_label(Some(&DepthBinding::None), true), "none");
}

#[test]
fn a_device_without_auto_depth_labels_its_implicit_depth_none() {
    assert_eq!(depth_target_label(None, false), "none");
}

#[test]
fn a_bound_standalone_depth_surface_labels_default() {
    let eager = DepthBinding::Eager(MetalHandle::NULL, BACK_BUFFER, RenderScale::IDENTITY);
    assert_eq!(depth_target_label(Some(&eager), true), "default");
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
        depth_target_label(Some(&depth), true),
        format!("{depth_id} level=2")
    );
}
