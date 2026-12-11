//! The address-space watch's heap clause across a `Reset` and across freed textures.
//!
//! Each workload runs in a process of its own and reads the watch's debug
//! breakdown, logged every 1200 presents, so the heap figures it reads are its
//! own device's. The heap outside the page boxes is what `d3d9.dll`'s
//! allocator has committed beyond the live page boxes: a `Reset` adds nothing
//! to it, and freed page boxes stay in it, reused by the next allocations, so
//! the heap stays within the most the page boxes ever held plus the heap
//! outside them on the last breakdown before the page boxes reached that peak
//! (the page boxes' peak, not the heap's; the first breakdown when none was
//! logged before it).

use std::time::{Duration, Instant};

use mtld3d_tests::{Harness, HarnessConfig, IndexBuffer, Surface, Texture, VertexBuffer};
use mtld3d_types::{
    D3D_OK, D3DFMT_A8R8G8B8, D3DFMT_D24S8, D3DFMT_INDEX16, D3DFVF_DIFFUSE, D3DFVF_TEX1, D3DFVF_XYZ,
    D3DLOCK_DISCARD, D3DMULTISAMPLE_2_SAMPLES, D3DPOOL_DEFAULT, D3DPOOL_MANAGED, D3DPOOL_SYSTEMMEM,
    D3DPRESENT_INTERVAL_IMMEDIATE, D3DPT_TRIANGLELIST, D3DRS_LIGHTING, D3DTA_TEXTURE,
    D3DTOP_SELECTARG1, D3DTSS_ALPHAARG1, D3DTSS_ALPHAOP, D3DTSS_COLORARG1, D3DTSS_COLOROP,
    D3DUSAGE_DYNAMIC, D3DUSAGE_RENDERTARGET, D3DUSAGE_WRITEONLY,
};

use super::{
    device::{logged_lines, run_in_private_log_child, running_as},
    render_target::textured_fullscreen_quad,
};

/// The children's log filter: the address-space watch's periodic breakdown.
const LOG_FILTER: &str = "warn,mtld3d::d3d9::mem_watch=debug";

/// A label only the periodic breakdown carries, not the watch's other lines.
const BREAKDOWN: &str = "; texture staging split ";

/// The executable name the `Reset` workload runs under.
const RESET_CHILD_NAME: &str = "reset-heap.exe";

/// The executable name the freed-texture workload runs under.
const FREED_CHILD_NAME: &str = "freed-page-boxes-heap.exe";

/// What the heap's peak may hold beyond the page boxes' peak and the heap outside them before it.
///
/// The reopen criterion of the heap clause: a log whose heap peaks higher than
/// the page boxes' peak, plus the heap outside the page boxes on the last
/// breakdown before the page boxes reached their peak (the page boxes' peak,
/// not the heap's; the first breakdown when none was logged before it), plus
/// this, holds memory that retention of the page-box peak does not explain.
/// It reads that line and not the first, because a game's other heap blocks
/// grow with what it loads. The freed-texture workload fills its first 600
/// textures before its first present, so when that fill sets the page boxes'
/// peak the criterion reads the log's first breakdown. The workload holds
/// every line to the figure on the first line it reads, which is sampled after
/// that fill and before the first release: the same state as the criterion's
/// line, not the same line. There the heap peaks 10 MiB above the page boxes'
/// peak with 11 MiB outside them on that line on the 32-bit leg, and 25 above
/// with 24 on the native leg, whose heap also holds the encoder's blocks. What
/// the allocator keeps of the released boxes is over 80 MiB after each
/// release, so the bound still tells reuse from growth.
const HEAP_SLACK_MIB: u64 = 32;

/// A `Reset` to a smaller multisampled back buffer adds nothing to the heap outside the page boxes.
///
/// The device starts at 1728x1117 with two back buffers and D24S8, draws 300
/// managed 256x256 textures with full chains, and holds the default-pool
/// resources of [`DefaultPool`], which it releases before the `Reset` and
/// creates and writes again after it, as a `Reset` requires. It resets to
/// 960x600 with two samples, the shape of a windowed game going fullscreen at
/// a lower mode, and writes every managed level again. The default-pool writes
/// take about 31 MiB of page boxes, which the static resources give up once
/// uploaded, so they show in the page boxes' peak, at least 24 MiB above the
/// live texture staging on both lines, rather than in the live total. The
/// heap outside the page boxes after the `Reset` stays within 8 MiB of what it
/// was before it.
#[test]
fn a_resizing_multisampled_reset_adds_nothing_to_the_heap_outside_page_boxes() {
    if running_as(RESET_CHILD_NAME) {
        reset_workload();
        return;
    }
    run_in_private_log_child(RESET_CHILD_NAME, LOG_FILTER);
}

/// Load, read a line, reset to 960x600 with two samples, reload, read another line.
fn reset_workload() {
    const TEXTURES: usize = 300;
    const SIDE: u32 = 256;
    let h = Harness::create(&HarnessConfig {
        width: 1728,
        height: 1117,
        depth_format: Some(D3DFMT_D24S8),
        back_buffer_count: 2,
        presentation_interval: D3DPRESENT_INTERVAL_IMMEDIATE,
        ..HarnessConfig::default()
    });
    sample_stage_zero(&h);
    let textures: Vec<Texture<'_>> = (0..TEXTURES)
        .map(|index| {
            let texture = h.create_texture(SIDE, SIDE, 0, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
            fill(&texture, SIDE, index);
            texture
        })
        .collect();
    let defaults = DefaultPool::create(&h, &textures);
    let before = present_for_next_line(&h, &textures);
    drop(defaults);
    let (hr, mut pp) = h.implicit_swapchain().present_parameters();
    assert_eq!(hr, D3D_OK, "GetPresentParameters");
    pp.back_buffer_width = 960;
    pp.back_buffer_height = 600;
    pp.multi_sample_type = D3DMULTISAMPLE_2_SAMPLES;
    pp.multi_sample_quality = 0;
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "Reset");
    sample_stage_zero(&h);
    for (index, texture) in textures.iter().enumerate() {
        fill(texture, SIDE, index + 1);
    }
    let _defaults = DefaultPool::create(&h, &textures);
    let after = present_for_next_line(&h, &textures);
    for line in [&before, &after] {
        let (peak, staging) = (
            figure(line, "page boxes peak "),
            figure(line, "texture staging "),
        );
        assert!(
            peak >= staging + 24,
            "the page boxes peaked at {peak} MiB with {staging} MiB of texture staging live, \
             so the default-pool writes did not go through page boxes: {line}"
        );
    }
    let (before_mib, after_mib) = (
        figure(&before, "outside page boxes "),
        figure(&after, "outside page boxes "),
    );
    assert!(
        after_mib <= before_mib + 8,
        "the heap outside page boxes grew from {before_mib} to {after_mib} MiB across the \
         Reset:\n{before}\n{after}"
    );
}

/// The default-pool resources a game holds and must release before a `Reset`.
struct DefaultPool<'h> {
    /// A 1024x1024 render target texture, drawn into.
    _target: Texture<'h>,
    /// A 1024x1024 D24S8 depth-stencil surface, bound while the target is drawn.
    _depth: Surface<'h>,
    /// A 512x512 dynamic texture, written with `DISCARD` and sampled.
    _dynamic: Texture<'h>,
    /// A static 1024x1024 texture with a full chain, written by `UpdateTexture`.
    _updated: Texture<'h>,
    /// A static 1024x1024 texture with a full chain, written through `LockRect`.
    _locked: Texture<'h>,
    /// A 16 MiB write-only vertex buffer, written through `Lock`.
    _vertices: VertexBuffer<'h>,
    /// A 4 MiB write-only 16-bit index buffer, written through `Lock`.
    _indices: IndexBuffer<'h>,
}

impl<'h> DefaultPool<'h> {
    /// Create the seven, write the ones the CPU fills and draw the textures into the target.
    ///
    /// The static textures are sampled in the target's frame with eight of
    /// `textures`. The back buffer and its depth surface are bound again
    /// before this returns, and their handles are released, so a `Reset` may
    /// follow.
    fn create(h: &'h Harness, textures: &[Texture<'h>]) -> Self {
        const TARGET_SIDE: u32 = 1024;
        const DYNAMIC_SIDE: u32 = 512;
        const STATIC_SIDE: u32 = 1024;
        const VERTEX_BYTES: u32 = 16 << 20;
        const INDEX_BYTES: u32 = 4 << 20;
        let updated = h.create_texture(
            STATIC_SIDE,
            STATIC_SIDE,
            0,
            0,
            D3DFMT_A8R8G8B8,
            D3DPOOL_DEFAULT,
        );
        {
            let source = h.create_texture(
                STATIC_SIDE,
                STATIC_SIDE,
                0,
                0,
                D3DFMT_A8R8G8B8,
                D3DPOOL_SYSTEMMEM,
            );
            fill(&source, STATIC_SIDE, 7);
            assert_eq!(
                h.update_texture_hr(&source, &updated),
                D3D_OK,
                "UpdateTexture"
            );
        }
        let locked = h.create_texture(
            STATIC_SIDE,
            STATIC_SIDE,
            0,
            0,
            D3DFMT_A8R8G8B8,
            D3DPOOL_DEFAULT,
        );
        fill(&locked, STATIC_SIDE, 9);
        let vertices = h.create_vertex_buffer(VERTEX_BYTES, D3DUSAGE_WRITEONLY, 0, D3DPOOL_DEFAULT);
        vertices
            .lock(0, 0, 0)
            .write(&vec![0x3F80_0000u32; (VERTEX_BYTES / 4) as usize]);
        let indices = h.create_index_buffer(
            INDEX_BYTES,
            D3DUSAGE_WRITEONLY,
            D3DFMT_INDEX16,
            D3DPOOL_DEFAULT,
        );
        indices
            .lock(0, 0, 0)
            .write(&vec![0u16; (INDEX_BYTES / 2) as usize]);
        let target = h.create_texture(
            TARGET_SIDE,
            TARGET_SIDE,
            1,
            D3DUSAGE_RENDERTARGET,
            D3DFMT_A8R8G8B8,
            D3DPOOL_DEFAULT,
        );
        let depth = h.create_depth_stencil_surface(TARGET_SIDE, TARGET_SIDE, D3DFMT_D24S8);
        let dynamic = h.create_texture(
            DYNAMIC_SIDE,
            DYNAMIC_SIDE,
            1,
            D3DUSAGE_DYNAMIC,
            D3DFMT_A8R8G8B8,
            D3DPOOL_DEFAULT,
        );
        let texels = vec![0xFF80_8080u32; (DYNAMIC_SIDE * DYNAMIC_SIDE) as usize];
        dynamic.lock_rect(0, D3DLOCK_DISCARD).write_u32_rect(
            DYNAMIC_SIDE as usize,
            DYNAMIC_SIDE as usize,
            &texels,
        );
        {
            let back = h.render_target(0);
            let (hr, implicit_depth) = h.depth_stencil_surface_hr();
            assert_eq!(hr, D3D_OK, "GetDepthStencilSurface");
            let implicit_depth = implicit_depth.expect("the implicit depth surface");
            assert_eq!(
                h.set_render_target(0, &target.surface_level(0)),
                D3D_OK,
                "bind the target"
            );
            assert_eq!(
                h.set_depth_stencil_surface(&depth),
                D3D_OK,
                "bind the depth"
            );
            h.render_once(0xFF00_0000, |d| {
                draw_each(
                    d,
                    textures.iter().take(8).chain([&dynamic, &updated, &locked]),
                );
            });
            assert_eq!(
                h.set_render_target(0, &back),
                D3D_OK,
                "bind the back buffer"
            );
            assert_eq!(
                h.set_depth_stencil_surface(&implicit_depth),
                D3D_OK,
                "bind the implicit depth"
            );
        }
        Self {
            _target: target,
            _depth: depth,
            _dynamic: dynamic,
            _updated: updated,
            _locked: locked,
            _vertices: vertices,
            _indices: indices,
        }
    }
}

/// Page boxes freed with their textures stay in the heap up to the page boxes' peak.
///
/// Three rounds fill the device to 600 managed textures of 16x16 to 512x512
/// with full chains, about 230 MiB of page boxes, and release six in ten of
/// them; then every texture goes, and the page boxes fall below half their
/// peak. The allocator keeps what the released boxes occupied, which shows as
/// heap outside the page boxes after each release, and hands it to the next
/// round's boxes, so on every line the heap's peak stays within the page
/// boxes' peak plus the heap outside the page boxes on the first line plus
/// [`HEAP_SLACK_MIB`].
#[test]
fn freed_page_boxes_keep_the_heap_within_the_page_box_peak() {
    if running_as(FREED_CHILD_NAME) {
        freed_workload();
        return;
    }
    run_in_private_log_child(FREED_CHILD_NAME, LOG_FILTER);
}

/// Fill to 600 textures and release most of them, three times, then release the rest.
fn freed_workload() {
    const ROUNDS: usize = 3;
    const LIVE: usize = 600;
    let h = Harness::create(&HarnessConfig {
        presentation_interval: D3DPRESENT_INTERVAL_IMMEDIATE,
        ..HarnessConfig::default()
    });
    sample_stage_zero(&h);
    let mut seed = 0x1234_5678u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 8
    };
    let mut live: Vec<Texture<'_>> = Vec::new();
    let mut lines = Vec::new();
    for _ in 0..ROUNDS {
        while live.len() < LIVE {
            let side = 16u32 << (next() % 6);
            let texture = h.create_texture(side, side, 0, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
            fill(&texture, side, next() as usize);
            live.push(texture);
        }
        lines.push(present_for_next_line(&h, &live));
        live.retain(|_| next() % 10 < 4);
        lines.push(present_for_next_line(&h, &live));
    }
    drop(live);
    lines.push(present_for_next_line(&h, &[]));
    let at_load = figure(&lines[0], "outside page boxes ");
    for line in &lines {
        let heap_peak = figure(line, "committed, peak ");
        let page_box_peak = figure(line, "page boxes peak ");
        assert!(
            heap_peak <= page_box_peak + at_load + HEAP_SLACK_MIB,
            "the heap peaked at {heap_peak} MiB with the page boxes' peak at {page_box_peak} \
             MiB and {at_load} MiB outside them at load:\n{}",
            lines.join("\n")
        );
    }
    let last = lines.last().expect("a line after the last release");
    assert!(
        figure(last, "page boxes ") < figure(last, "page boxes peak ") / 2,
        "releasing every texture left the page boxes near their peak: {last}"
    );
}

/// Have stage 0 output the bound texture under the textured quad's FVF.
fn sample_stage_zero(h: &Harness) {
    for (state, value) in [
        (D3DTSS_COLOROP, D3DTOP_SELECTARG1),
        (D3DTSS_COLORARG1, D3DTA_TEXTURE),
        (D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
        (D3DTSS_ALPHAARG1, D3DTA_TEXTURE),
    ] {
        assert_eq!(
            h.set_texture_stage_state(0, state, value),
            D3D_OK,
            "SetTextureStageState"
        );
    }
    assert_eq!(
        h.set_render_state(D3DRS_LIGHTING, 0),
        D3D_OK,
        "lighting off"
    );
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1),
        D3D_OK,
        "SetFVF"
    );
}

/// Write every level of a square `top`-sided A8R8G8B8 texture with one colour.
fn fill(texture: &Texture<'_>, top: u32, seed: usize) {
    let colour = 0xFF00_0000 | u32::try_from(seed % 0x00FF_FFFF).expect("a 24-bit colour");
    for level in 0..texture.level_count() {
        let side = (top >> level).max(1) as usize;
        let texels = vec![colour; side * side];
        texture
            .lock_rect(level, 0)
            .write_u32_rect(side, side, &texels);
    }
}

/// Draw every texture once, then present until a breakdown sampled after that frame, and return it.
///
/// The first frame samples all of `textures`, so each is uploaded and in use
/// before the line that counts it. A sample can be in flight when that frame
/// ends: the watch logs a breakdown a present or two after its sample. So the
/// first line logged after the frame may describe the state before it, and
/// the second one, sampled 1200 presents after the first, is the one
/// returned. Later frames draw eight of the textures each.
fn present_for_next_line(h: &Harness, textures: &[Texture<'_>]) -> String {
    /// How long the workload presents before it gives up on the line.
    ///
    /// Below the bound at which the parent kills its child
    /// (`mtld3d_tests::CHILD_BOUND`), so a line that never comes fails here
    /// with its own message.
    const BOUND: Duration = Duration::from_secs(30);
    h.render_once(0xFF00_0000, |d| draw_each(d, textures.iter()));
    let logged = logged_lines(BREAKDOWN).len();
    let deadline = Instant::now() + BOUND;
    let mut frame = 0usize;
    loop {
        h.render_once(0xFF00_0000, |d| {
            let start = frame * 8;
            draw_each(
                d,
                (start..start + 8).filter_map(|k| textures.get(k % textures.len().max(1))),
            );
        });
        frame += 1;
        if frame.is_multiple_of(50)
            && let Some(line) = logged_lines(BREAKDOWN).into_iter().nth(logged + 1)
        {
            return line;
        }
        assert!(
            Instant::now() < deadline,
            "no second breakdown logged within {BOUND:?} of presents"
        );
    }
}

/// Draw a full-target quad sampling each of `textures` in turn.
fn draw_each<'a, 'h: 'a>(h: &Harness, textures: impl Iterator<Item = &'a Texture<'h>>) {
    let quad = textured_fullscreen_quad();
    for texture in textures {
        assert_eq!(h.set_texture(0, texture), D3D_OK, "SetTexture");
        assert_eq!(
            h.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad),
            D3D_OK,
            "draw"
        );
    }
}

/// The MiB figure that follows `label` in an address-space breakdown.
fn figure(line: &str, label: &str) -> u64 {
    let (_, rest) = line
        .split_once(label)
        .unwrap_or_else(|| panic!("the line names `{label}`: {line}"));
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits
        .parse()
        .unwrap_or_else(|_| panic!("`{label}` is followed by a number of MiB: {line}"))
}
