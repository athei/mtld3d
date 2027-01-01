//! The end-to-end suite, one test binary so one Wine process runs it all.
//!
//! Every module here drives the real `d3d9.dll` through the shared
//! [`mtld3d_tests::Harness`], and the tests of all of them run on the
//! threads of this one process, each with its own device. The five files
//! that stay outside are the ones that need a process of their own:
//! `exit_code.rs` ends the process it runs in, `unload.rs` frees the
//! library, so nothing else may keep it mapped, `unload_after_device.rs`
//! frees it after a device has pinned it and ends the process it runs in,
//! `snmalloc_drift.rs` installs its own global allocator, and
//! `thread_exit.rs` reads the process-wide pool of allocators, which other
//! tests' threads would stir.
//! `COVERAGE.md` indexes the modules; this file only declares them.
//!
//! The tests that need Win32 live in the `win32` tree, declared once here
//! under `cfg(windows)`, and the ones that need the native build in the
//! `native` tree, declared once under `cfg(target_os = "macos")`. `d3d8` is
//! declared for the i686 PE build and the native build, the two that carry a
//! Direct3D 8 frontend; every other module holds on every platform.

mod a2b10g10r10;
mod a2r10g10b10;
mod additional_swap_chain;
mod async_compile;
mod ati2;
mod back_buffer_chain;
mod bench;
mod bench_api_cost;
mod bench_back_buffer_load;
mod bench_buffers;
mod bench_clock;
mod bench_cold_start;
mod bench_crossing;
mod bench_frame_shape;
mod bench_perf_rules;
mod bench_query;
mod bench_readback;
mod bench_shader_stutter;
mod bench_sprite_scratch;
mod bench_streaming;
mod bench_wow112;
mod buffer_release;
mod buffers;
mod clip_planes;
// Direct3D 8 is the PE build's `d3d8.dll`, built for i686 alone, and the
// native build's `Direct3DCreate8`; the x64 and ARM64 PE legs have neither.
#[cfg(any(target_arch = "x86", target_os = "macos"))]
mod d3d8;
mod d3d9ex;
mod d3d9ex_reset;
mod d3d9ex_resources;
mod d3d9ex_shared_texture;
mod device;
mod draw;
mod dxt_volume;
mod dynamic_depth;
mod failure_exits;
mod ff_vertex_pipeline;
mod format_agreement;
mod format_query;
mod frame_latency;
mod implicit_surface;
mod lock_lifetime;
mod mrt;
mod msaa;
mod multi_device;
mod multithreaded;
#[cfg(target_os = "macos")]
mod native;
mod no_color_passes;
mod null_target;
mod one_off_passes;
mod packed10;
mod points;
mod present_split;
mod query;
mod range_fog;
mod relative_constants;
mod render_scale;
mod render_states;
mod render_target;
mod render_target_staging;
mod reset_heap;
mod resource_misc;
mod same_size_reset;
mod samplers;
mod sampling_views;
mod shaders;
mod shared_index_pages;
mod smoke;
mod software_vertex_processing;
mod state_block;
mod streams;
mod subresource_identity;
mod table_fog;
mod texture_stages;
mod texture_versions;
mod textures;
mod transforms_ff;
mod unaligned_pointers;
mod unix_encoder;
mod unshown_pacing;
mod unwritten_levels;
mod vertex_decl;
mod wide_stretch;
#[cfg(windows)]
mod win32;
mod window_lifecycle;
mod wireframe;
