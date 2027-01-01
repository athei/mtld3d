//! Shared support library for the mtld3d end-to-end test suite.
//!
//! Every integration test under `tests/` drives the real `d3d9.dll` through a
//! [`Harness`]: one factory + window + device, with safe wrappers around the
//! COM vtables and RAII `resource` handles. All FFI and `unsafe` live here so
//! the test files read as plain D3D9 call sequences with pixel/`HRESULT`
//! assertions. D3D9 constants come from `mtld3d_types`; nothing is restated.
//!
//! The COM dispatch is the same on every platform. What the suite needs of
//! the system it runs on (windows, the message queue, the factory exports,
//! process control) sits behind `platform`, whose system imports and
//! platform `cfg`s stay in `platform.rs` and `platform/`. The items every
//! platform has are re-exported here; [`os`] carries what only this
//! platform's own tests reach.

// Linked into every test executable for what it defines of MSVC's static CRT
// (`unix/shared/src/msvc_crt.rs`), which std and the compiler need and the CRT
// the executables link (`build.rs`) lacks.
extern crate mtld3d_shared as _;

mod check;
mod failure_exit;
mod harness;
mod in_flight;
mod pixel;
mod platform;
mod reread;
mod resource;
mod shared;
mod vertex;
mod vtbl;

pub use harness::{
    CHILD_BOUND, ChildEnd, DrawIndexedUpParams, Factory, Harness, HarnessConfig, UNWRITTEN,
    assert_child_passed_one_test, assert_child_started_one_test, config_value, config_var,
    display_mode_holder, extended::SharedHandle, render_scale_is_identity, run_child,
};
pub use in_flight::{current_test_path, spawn_scoped, tests_run_one_at_a_time};
pub use pixel::{Rgba8, assert_pixel_approx, assert_pixel_eq};
pub use platform::{
    GuardedSlice, MemorySample, WindowStyle, copy_test_executable, cpu_time, create_window,
    destroy_window, direct3d_create8, os, pump, resize_window,
};
pub use reread::{Reading, assert_or_reread};
pub use resource::{
    BufferLock, CubeTexture, IndexBuffer, LockedRect, PRESENT_STATS_GUARD,
    PRESENT_STATS_PROBE_BYTES, PixelShader, Query, StateBlock, Surface, SurfaceDc, SwapChain,
    Texture, VertexBuffer, VertexDeclaration, VertexShader, Volume, VolumeTexture,
};
pub use shared::{SharedDevice, SharedQuery, SharedTexture, SharedVertexBuffer};
pub use vertex::{
    LitVertex, PosColorVertex, PosVertex, RhwTexturedVertex, RhwVertex, SpecularVertex,
    TexturedVertex, Vertex, VolumeVertex,
};
pub use vtbl::deref_vtbl;
