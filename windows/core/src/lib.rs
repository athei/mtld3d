//! Pure-Rust d3d9 helpers shared by `d3d9.dll`.
//!
//! Host-testable: no COM, no `raw-dylib`, no `winecrt0`. Consumed by
//! `windows/d3d9` as an rlib.

/// `log` target for every mtld3d-core call site *except* `dxso::*` and `perf`.
///
/// Shares the COM layer's `"mtld3d::d3d9"` target — these modules were
/// carved out of `d3d9.dll` and from a user's perspective they're still
/// the d3d9 layer. The `dxso` submodule logs to `"mtld3d::dxso"`, `perf`
/// logs to `"mtld3d::perf"`.
const LOG_TARGET: &str = "mtld3d::d3d9";

pub mod address_space;
pub mod api_lock;
pub mod app_profile;
pub mod async_compile;
pub mod back_buffer_ring;
pub mod buffer_backing;
pub mod buffer_rename;
pub mod build_index;
pub mod caps;
pub mod capture_chord;
pub mod config;
pub mod convert;
pub mod crash_report;
pub mod cursor;
pub mod d3d8;
pub mod departed_textures;
pub mod depth_plane;
pub mod depth_stencil_state;
pub mod depth_texture;
pub mod device_followers;
pub mod device_refs;
pub mod dirty_range;
pub mod dirty_rect;
pub mod display_mode;
pub mod draw_data;
pub mod dxso;
pub mod encoder_config;
pub mod encoder_data;
pub mod encoder_draw;
pub mod encoder_failure;
pub mod encoder_packet;
pub mod encoder_records;
pub mod encoder_reply;
pub mod encoder_value;
pub mod extended;
pub mod fetch4;
pub mod ff_state;
pub mod format;
pub mod format_probe;
pub mod fpu;
pub mod frame_dump;
pub mod frame_latency;
pub mod fullscreen_log;
pub mod fullscreen_resize;
pub mod gamma;
pub mod gpu_caps;
pub mod guest_completions;
pub mod guest_pages;
pub mod guest_queries;
pub mod held_pages;
pub mod hud_stats;
pub mod ids;
pub mod level_authority;
pub mod multisample;
pub mod open_locks;
pub mod page_box;
pub mod page_box_pool;
pub mod passes;
pub mod pe_imports;
pub mod pending_reads;
pub mod perf;
pub mod pipeline_memo;
pub mod pipeline_state;
pub mod pixel_convert;
pub mod planar_yuv;
pub mod pool;
pub mod present;
pub mod process_vertices;
pub mod ps_draw;
pub mod query_fence;
pub mod readback;
pub mod render_scale;
pub mod render_state;
pub mod reset_summary;
pub mod sampler_state;
pub mod scratch;
#[cfg(feature = "disk-cache")]
pub mod shader_cache;
pub mod shader_compile_stats;
pub mod shader_constants;
pub mod shader_create;
pub mod shader_emit;
pub mod shader_key;
pub mod shader_prewarm;
pub mod shared_pages;
pub mod shared_texture;
pub mod snapshot;
pub mod staging_coverage;
pub mod startup_work;
pub mod state_trace;
pub mod streams;
pub mod stretch_rect;
pub mod surface_lock;
pub mod tagged;
#[cfg(all(test, feature = "disk-cache"))]
#[path = "../../../unix/shared/src/test_dir.rs"]
mod test_dir;
pub mod texture_flags;
pub mod texture_staging;
pub mod texture_versions;
pub mod thread_wait;
pub mod upload_pass;
pub mod upload_recovery;
pub mod upload_redirty;
pub mod upload_snapshot;
pub mod validate_device;
pub mod vertex_processing;
pub mod visibility;
pub mod vs_draw;
pub mod watch_handoff;
pub mod window_pos;
pub mod window_steps;
pub mod window_subclass;
