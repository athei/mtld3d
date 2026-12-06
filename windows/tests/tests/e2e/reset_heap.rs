//! The address-space watch's heap clause across a `Reset` and across freed textures.
//!
//! Each workload runs in a process of its own and reads the watch's debug
//! lines, logged every 1200 presents, so the heap figures it reads are its own
//! device's. The heap outside the page boxes is what `d3d9.dll`'s allocator
//! has committed beyond the live page boxes: a `Reset` adds nothing to it,
//! and freed page boxes stay in it, reused by the next allocations, so the
//! heap stays within the most the page boxes ever held.

use std::time::{Duration, Instant};

use mtld3d_tests::{Harness, HarnessConfig, Texture};
use mtld3d_types::{
    D3D_OK, D3DFMT_A8R8G8B8, D3DFMT_D24S8, D3DFVF_DIFFUSE, D3DFVF_TEX1, D3DFVF_XYZ,
    D3DMULTISAMPLE_2_SAMPLES, D3DPOOL_MANAGED, D3DPRESENT_INTERVAL_IMMEDIATE, D3DPT_TRIANGLELIST,
    D3DRS_LIGHTING, D3DTA_TEXTURE, D3DTOP_SELECTARG1, D3DTSS_ALPHAARG1, D3DTSS_ALPHAOP,
    D3DTSS_COLORARG1, D3DTSS_COLOROP,
};

use super::{
    device::{logged_lines, run_in_private_log_child, running_as},
    render_target::textured_fullscreen_quad,
};

/// The children's log filter: the address-space watch's periodic breakdown.
const LOG_FILTER: &str = "warn,mtld3d::d3d9::mem_watch=debug";

/// The executable name the `Reset` workload runs under.
const RESET_CHILD_NAME: &str = "reset-heap.exe";

/// The executable name the freed-texture workload runs under.
const FREED_CHILD_NAME: &str = "freed-page-boxes-heap.exe";

/// What the heap may hold beyond the page boxes' peak: the image's other blocks.
///
/// The 32-bit leg peaks 6 MiB above the page boxes' peak in this workload and
/// the native 64-bit leg 17 MiB; what the allocator kept of the released
/// boxes is over 80 MiB after each release, so the bound still tells reuse
/// from growth.
const HEAP_SLACK_MIB: u64 = 32;

/// A `Reset` to a smaller multisampled back buffer adds nothing to the heap outside the page boxes.
///
/// The device starts at 1728x1117 with two back buffers and D24S8, draws 300
/// managed 256x256 textures with full chains, and resets to 960x600 with two
/// samples, the shape of a windowed game going fullscreen at a lower mode.
/// Every level is written again after the `Reset`. The heap outside the page
/// boxes after it stays within 8 MiB of what it was before it.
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
    let before = present_for_next_line(&h, &textures);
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
    let after = present_for_next_line(&h, &textures);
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

/// Page boxes freed with their textures stay in the heap up to the page boxes' peak.
///
/// Three rounds fill the device to 600 managed textures of 16x16 to 512x512
/// with full chains, about 230 MiB of page boxes, and release six in ten of
/// them; then every texture goes. The allocator keeps what the released
/// boxes occupied, which shows as heap outside the page boxes after each
/// release, and hands it to the next round's boxes, so on every line the
/// heap's peak stays within [`HEAP_SLACK_MIB`] of the page boxes' peak.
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
    for line in &lines {
        let heap_peak = figure(line, "committed, peak ");
        let page_box_peak = figure(line, "page boxes peak ");
        assert!(
            heap_peak <= page_box_peak + HEAP_SLACK_MIB,
            "the heap peaked at {heap_peak} MiB with the page boxes' peak at {page_box_peak} \
             MiB:\n{}",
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

/// Draw frames sampling `textures` until the watch logs one more line, and return it.
///
/// Each frame draws eight of them, so every texture is uploaded and in use
/// by the time the line counts it.
fn present_for_next_line(h: &Harness, textures: &[Texture<'_>]) -> String {
    /// How long the workload presents before it gives up on the line.
    const BOUND: Duration = Duration::from_secs(60);
    let logged = logged_lines("address space:").len();
    let deadline = Instant::now() + BOUND;
    let quad = textured_fullscreen_quad();
    let mut frame = 0usize;
    loop {
        h.render_once(0xFF00_0000, |d| {
            let drawn =
                (0..8).filter_map(|k| textures.get((frame * 8 + k) % textures.len().max(1)));
            for texture in drawn {
                assert_eq!(d.set_texture(0, texture), D3D_OK, "SetTexture");
                assert_eq!(
                    d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad),
                    D3D_OK,
                    "draw"
                );
            }
        });
        frame += 1;
        if frame.is_multiple_of(50)
            && let Some(line) = logged_lines("address space:").into_iter().nth(logged)
        {
            return line;
        }
        assert!(
            Instant::now() < deadline,
            "no address-space line logged within {BOUND:?} of presents"
        );
    }
}

/// The MiB figure that follows `label` in an address-space watch line.
fn figure(line: &str, label: &str) -> u64 {
    let (_, rest) = line
        .split_once(label)
        .unwrap_or_else(|| panic!("the line names `{label}`: {line}"));
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits
        .parse()
        .unwrap_or_else(|_| panic!("`{label}` is followed by a number of MiB: {line}"))
}
