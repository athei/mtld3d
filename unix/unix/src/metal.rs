mod blit;
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
mod bounded_cast;
mod buffer;
mod capture;
mod clear_quad;
mod command;
pub mod depth_transfer;
mod device;
mod frame_signal;
mod gamma;
mod gpu_time;
pub mod handle;
mod layer;
mod letterbox;
mod macdrv;
mod null_texture;
mod pipeline;
mod present;
mod presenter;
mod record;
mod sampler;
mod shader;
mod shared_texture;
pub mod submission;
#[cfg(test)]
mod test_device;
mod texture;
mod transient;
mod upload_quad;
mod upscale;

pub use blit::ensure_blit_pipeline;
pub use bounded_cast::f64_to_u32_saturating;
pub use buffer::{create_buffers, destroy_buffer};
pub use capture::{capture_layer_loaded, log_metal_tools, start_capture, stop_capture};
pub use clear_quad::ensure_clear_quad_pipeline;
pub use command::{BlitArgs, blit_texture_to_buffer, submit_frame, wait_for_gpu_retire};
pub use device::{create_command_queue, default_device_info, destroy_command_queue};
pub use frame_signal::{FrameSignal, FrameWait, PACED_PRESENT_CAP};
pub use gamma::set_gamma_ramp;
pub use layer::{LayerAttachRequest, PresentPacing};
pub use macdrv::{
    INSTALLS_CRASH_HANDLER, attach_metal_layer, detach_metal_layer, main_display_panel_pixels,
    present_client_surface, retain_attached_view, retire_metal_view, run_on_main_thread,
    run_on_main_thread_async, set_cursor_overlay, set_display_sync_enabled, view_pixels,
};
pub use mtld3d_shared::perf::init_tracking_enabled;
pub use pipeline::{create_render_pipeline, destroy_render_pipeline};
pub use presenter::{set_wait_policy, wait_for_present_idle};
pub use record::DeviceRecord;
pub use sampler::{create_sampler_state, destroy_sampler_state};
pub use shader::{compile_shader_library, destroy_function, destroy_library};
pub use shared_texture::{create_shared_texture, open_shared_texture};
#[cfg(test)]
pub use test_device::test_device;
pub use texture::{
    OPAQUE_BLACK, TRANSPARENT_BLACK, TextureClearBatch, clear_new_color_textures,
    create_backbuffer, create_color_target, create_depth_stencil_state, create_depth_texture,
    create_msaa_companion, create_texture_slice_view, create_textures, destroy_depth_stencil_state,
    destroy_texture,
};
pub use upload_quad::ensure_upload_pipeline;
pub use upscale::is_supported as upscale_is_supported;
