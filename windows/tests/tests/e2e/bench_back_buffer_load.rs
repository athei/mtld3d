//! A frame that covers the back buffer with one quad and never clears it.
//!
//! Guards what a game pays for the load of the back buffer when the load is
//! of no use to it: its first pass opens with no `Clear`, so the layer loads
//! the earlier frame, and the pass then draws an opaque quad over all of it,
//! which D3D9 gives the layer no cheap way to know. The load moves the whole
//! back buffer from memory into the tiles once a frame, so its cost grows
//! with the back buffer and shows in the GPU's time alone.
//!
//! The quad's texture is noise, which the GPU's lossless compression cannot
//! shrink, so the load moves every byte. [`BALLAST`] passes over an offscreen
//! target of the same size precede it, loaded and stored the same way on
//! every build: they keep the GPU busy enough to hold its clock and make a
//! frame's GPU time that of a light game. Read `perf.gpu_frame_ms`, the GPU
//! time of the frame's command buffer, in the comparison of two builds; the
//! frame time holds the CPU's work beside it.

use std::time::SystemTime;

use mtld3d_tests::{Harness, HarnessConfig, MemorySample, Surface, Texture, TexturedVertex};
use mtld3d_types::{
    D3DCULL_NONE, D3DFMT_X8R8G8B8, D3DFVF_DIFFUSE, D3DFVF_TEX1, D3DFVF_XYZ,
    D3DMULTISAMPLE_4_SAMPLES, D3DMULTISAMPLE_NONE, D3DPOOL_MANAGED, D3DPRESENT_INTERVAL_IMMEDIATE,
    D3DPT_TRIANGLESTRIP, D3DRS_CULLMODE, D3DRS_LIGHTING, D3DRS_ZENABLE, D3DTA_TEXTURE,
    D3DTOP_SELECTARG1, D3DTSS_COLORARG1, D3DTSS_COLOROP,
};

use crate::bench::{
    Class, Direction, FrameClock, FrameWork, LayerLog, Metrics, TscClock, Value, memory_section,
    ok, ratio, write_report,
};

/// Edge of the noise texture, repeated over the target one texel to a pixel.
const NOISE_EDGE: u32 = 1024;
/// Full-size offscreen passes drawn before the back buffer's.
const BALLAST: u32 = 4;
const WARM_UP_FRAMES: u32 = 60;
/// The measured phase is at least this many frames and at least one perf window long.
const MEASURED_FRAMES: usize = 300;

/// One quad over an uncleared 2560x1440 back buffer: warm up, time.
#[test]
#[ignore = "benchmark, run by `make bench`"]
fn back_buffer_load_1440p() {
    covered_back_buffer("back_buffer_load_1440p", (2560, 1440), D3DMULTISAMPLE_NONE);
}

/// One quad over an uncleared 2560x1440 back buffer at 4x multisampling: warm up, time.
#[test]
#[ignore = "benchmark, run by `make bench`"]
fn back_buffer_load_1440p_4x() {
    covered_back_buffer(
        "back_buffer_load_1440p_4x",
        (2560, 1440),
        D3DMULTISAMPLE_4_SAMPLES,
    );
}

/// One quad over an uncleared 3840x2160 back buffer: warm up, time.
#[test]
#[ignore = "benchmark, run by `make bench`"]
fn back_buffer_load_2160p() {
    covered_back_buffer("back_buffer_load_2160p", (3840, 2160), D3DMULTISAMPLE_NONE);
}

/// One quad over an uncleared 3840x2160 back buffer at 4x multisampling: warm up, time.
#[test]
#[ignore = "benchmark, run by `make bench`"]
fn back_buffer_load_2160p_4x() {
    covered_back_buffer(
        "back_buffer_load_2160p_4x",
        (3840, 2160),
        D3DMULTISAMPLE_4_SAMPLES,
    );
}

/// Run and report the benchmark `name` on a windowed `DISCARD` back buffer of `size`.
fn covered_back_buffer(name: &str, size: (u32, u32), multi_sample_type: u32) {
    // Before the device: its creation logs, so the layer log is written after
    // this mark whatever the benchmark's warm-up logs.
    let tsc = TscClock::calibrated();
    let since = SystemTime::now();
    let before = MemorySample::now();
    let h = Harness::create(&HarnessConfig {
        width: size.0,
        height: size.1,
        multi_sample_type,
        presentation_interval: D3DPRESENT_INTERVAL_IMMEDIATE,
        // The larger size does not fit every panel, and a back buffer the
        // layer rasterizes smaller would load less than the size named.
        config_entries: "render.panelFit=false",
        ..HarnessConfig::default()
    });
    let started = TscClock::now();
    let scene = Scene::new(&h, size);
    for _ in 0..WARM_UP_FRAMES {
        assert!(h.pump(), "WM_QUIT during warm-up");
        scene.render();
        ok(h.present(), "Present");
    }
    let log = LayerLog::find(since);
    let warm_up = TscClock::since(started);
    let warm = MemorySample::now();

    let start = log.start_span(started, || {
        assert!(h.pump(), "WM_QUIT outside the measured frames");
        scene.render();
        ok(h.present(), "Present");
    });
    let mut clock = FrameClock::start(MEASURED_FRAMES * 4);
    while clock.frames() < MEASURED_FRAMES || clock.elapsed() < start.length() {
        assert!(h.pump(), "WM_QUIT during the measured frames");
        scene.render();
        clock.present(&h);
    }
    let end = MemorySample::now();
    let span = start.end(&log, || {
        assert!(h.pump(), "WM_QUIT outside the measured frames");
        scene.render();
        ok(h.present(), "Present");
    });

    let stats = clock.stats();
    let body = format!(
        "shape: back buffer {width}x{height} X8R8G8B8, multisample type {multi_sample_type}, \
         windowed DISCARD, fixed-function quads sampling a {NOISE_EDGE}x{NOISE_EDGE} noise texture\n\
         per frame: {BALLAST} full-size passes over an offscreen target, then one opaque quad \
         over the whole back buffer; nothing clears\n\
         warm-up: {WARM_UP_FRAMES} frames in {warm_up:.2?}\n\
         measured: {frames} frames in {elapsed:.2?} (at least {MEASURED_FRAMES} frames \
         and {length:?}, {start})\n\
         frame time (Present to Present): {row}\n{memory}{perf}",
        width = size.0,
        height = size.1,
        frames = stats.frames,
        elapsed = clock.elapsed(),
        row = stats.row(),
        memory = memory_section(&before, &warm, &end),
        start = span.start(),
        length = span.length(),
        perf = span.perf_rows(&log).section(),
    );
    let mut metrics = Metrics::new(name, &h, &tsc);
    metrics.frame_rows("frame", &stats);
    metrics.metric(
        "measured.frames",
        Value::Count(u64::try_from(stats.frames).expect("count fits u64")),
        Direction::Higher,
        Class::Info,
    );
    metrics.metric(
        "warmup.ms",
        Value::Ms(warm_up),
        Direction::Lower,
        Class::Info,
    );
    metrics.metric(
        "measured.ms",
        Value::Ms(clock.elapsed()),
        Direction::Lower,
        Class::Info,
    );
    metrics.memory(&before, &warm, &end);
    metrics.meta("window_s", &span.window_s());
    metrics.perf(&span.perf_kv(&log), &FrameWork::Fixed);
    write_report(&metrics, &log, &body);
}

/// The targets, the noise and the quad that covers a target with it.
struct Scene<'h> {
    h: &'h Harness,
    back_buffer: Surface<'h>,
    /// Two targets drawn in turn, so that every pass is one of its own.
    ballast: [Surface<'h>; 2],
    /// Kept alive for the stage binding.
    _noise: Texture<'h>,
    quad: [TexturedVertex; 4],
}

impl<'h> Scene<'h> {
    fn new(h: &'h Harness, size: (u32, u32)) -> Self {
        let noise = noise_texture(h);
        ok(
            h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1),
            "SetFVF",
        );
        ok(h.set_render_state(D3DRS_LIGHTING, 0), "lighting off");
        ok(h.set_render_state(D3DRS_ZENABLE, 0), "depth off");
        ok(h.set_render_state(D3DRS_CULLMODE, D3DCULL_NONE), "cull off");
        ok(
            h.set_texture_stage_state(0, D3DTSS_COLOROP, D3DTOP_SELECTARG1),
            "colour op",
        );
        ok(
            h.set_texture_stage_state(0, D3DTSS_COLORARG1, D3DTA_TEXTURE),
            "colour arg",
        );
        ok(h.set_texture(0, &noise), "SetTexture");
        let target = || h.create_render_target(size.0, size.1, D3DFMT_X8R8G8B8);
        Self {
            h,
            back_buffer: h.back_buffer(0),
            ballast: [target(), target()],
            _noise: noise,
            quad: covering_quad(size),
        }
    }

    /// One frame up to its `Present`: the ballast, then the back buffer, and no clear.
    fn render(&self) {
        let h = self.h;
        ok(h.begin_scene(), "BeginScene");
        for pass in 0..BALLAST {
            self.cover(&self.ballast[usize::from(pass % 2 == 1)]);
        }
        self.cover(&self.back_buffer);
        ok(h.end_scene(), "EndScene");
    }

    /// Draw the noise over the whole of `target`.
    fn cover(&self, target: &Surface<'_>) {
        ok(self.h.set_render_target(0, target), "SetRenderTarget");
        ok(
            self.h.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &self.quad),
            "DrawPrimitiveUP",
        );
    }
}

/// A managed X8R8G8B8 texture of incompressible texels.
fn noise_texture(h: &Harness) -> Texture<'_> {
    let texture = h.create_texture(
        NOISE_EDGE,
        NOISE_EDGE,
        1,
        0,
        D3DFMT_X8R8G8B8,
        D3DPOOL_MANAGED,
    );
    let mut state = 0x9E37_79B9_u32;
    let texels: Vec<u32> = (0..NOISE_EDGE * NOISE_EDGE)
        .map(|_| {
            // Marsaglia's xorshift32.
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        })
        .collect();
    let edge = usize::try_from(NOISE_EDGE).expect("texture edge fits usize");
    texture.lock_rect(0, 0).write_u32_rect(edge, edge, &texels);
    texture
}

/// A quad over a whole target of `size`, repeating the noise one texel to a pixel.
fn covering_quad(size: (u32, u32)) -> [TexturedVertex; 4] {
    let (right, bottom) = (ratio(size.0, NOISE_EDGE), ratio(size.1, NOISE_EDGE));
    [
        (-1.0, 1.0, 0.0, 0.0),
        (1.0, 1.0, right, 0.0),
        (-1.0, -1.0, 0.0, bottom),
        (1.0, -1.0, right, bottom),
    ]
    .map(|(x, y, u, v)| TexturedVertex {
        x,
        y,
        z: 0.5,
        color: 0xFFFF_FFFF,
        u,
        v,
    })
}
