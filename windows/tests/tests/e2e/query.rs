//! Query objects: the EVENT fence path (issue → get-data signalled).

use std::collections::{BTreeMap, BTreeSet};

use mtld3d_tests::{Harness, HarnessConfig, PosColorVertex, Query};
use mtld3d_types::{
    D3DCLEAR_TARGET, D3DCLEAR_ZBUFFER, D3DCMP_LESS, D3DERR_NOTAVAILABLE, D3DFMT_D24S8,
    D3DFMT_X8R8G8B8, D3DFVF_DIFFUSE, D3DFVF_XYZ, D3DGETDATA_FLUSH, D3DISSUE_BEGIN, D3DISSUE_END,
    D3DLOCK_DISCARD, D3DLOCK_NOOVERWRITE, D3DPOOL_DEFAULT, D3DPT_TRIANGLELIST, D3DQUERYTYPE_EVENT,
    D3DQUERYTYPE_OCCLUSION, D3DQUERYTYPE_TIMESTAMP, D3DQUERYTYPE_TIMESTAMPDISJOINT,
    D3DQUERYTYPE_TIMESTAMPFREQ, D3DRS_LIGHTING, D3DRS_ZENABLE, D3DRS_ZFUNC, D3DUSAGE_DYNAMIC,
    D3DUSAGE_WRITEONLY, S_FALSE,
};

use super::device::{logged_lines, run_in_private_log_child, running_as};

/// Poll an EVENT query without other calls that could submit its work.
fn wait_for_event(q: &Query<'_>, flags: u32) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let (hr, value) = q.data_u32(flags);
        assert!(hr == 0 || hr == S_FALSE, "GetData reported {hr:#x}");
        assert_eq!(value, u32::from(hr == 0), "BOOL disagrees with status");
        if hr == 0 {
            break;
        }
        assert!(std::time::Instant::now() < deadline, "EVENT did not retire");
        std::thread::yield_now();
    }
}

/// A full-frame quad in clip space at depth `z`, one solid colour.
const fn full_frame_quad(z: f32) -> [PosColorVertex; 6] {
    [
        quad_vertex(-1.0, 1.0, z),
        quad_vertex(1.0, 1.0, z),
        quad_vertex(-1.0, -1.0, z),
        quad_vertex(1.0, 1.0, z),
        quad_vertex(1.0, -1.0, z),
        quad_vertex(-1.0, -1.0, z),
    ]
}

/// The quad every counting draw that has no depth buffer under it uses.
const FULL_FRAME_QUAD: [PosColorVertex; 6] = full_frame_quad(0.5);

const fn quad_vertex(x: f32, y: f32, z: f32) -> PosColorVertex {
    PosColorVertex {
        x,
        y,
        z,
        color: 0xFF00_FF00,
    }
}

/// Put the device in the fixed-function state the counting draws below need.
fn arm_for_counting_draws(h: &Harness) {
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0);
    h.select_diffuse_stage(0);
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE), 0);
}

/// Draw the full-frame quad, asserting the call succeeded.
fn draw_full_frame(h: &Harness, what: &str) {
    assert_eq!(
        h.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &FULL_FRAME_QUAD),
        0,
        "{what}"
    );
}

/// Draw the full-frame quad at depth `z`, asserting the call succeeded.
fn draw_full_frame_at(h: &Harness, z: f32, what: &str) {
    assert_eq!(
        h.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &full_frame_quad(z)),
        0,
        "{what}"
    );
}

/// Read a finished occlusion count, asserting `GetData` reported a result.
fn occlusion_count(q: &Query<'_>, what: &str) -> u32 {
    let (hr, count) = q.data_u32(D3DGETDATA_FLUSH);
    assert_eq!(hr, 0, "GetData(FLUSH) for {what}");
    count
}

/// Assert a count is `frames` full frames' worth, within the rounding a scale costs.
fn assert_full_frames(count: u32, frames: u32, dims: (u32, u32), what: &str) {
    let expected = frames * dims.0 * dims.1;
    assert!(
        count.abs_diff(expected) <= expected / 100,
        "{what}: expected {frames} full frame(s) counted (~{expected} samples), got {count}"
    );
}

#[test]
fn event_query_signals() {
    // `query.eventImmediate` is pinned false here and in every EVENT fence case
    // below, so none of them can be satisfied by the immediate answer.
    let h = Harness::with_config("query.eventImmediate=false");
    // Null-out probe: a supported type returns S_OK.
    assert_eq!(
        h.query_supported(D3DQUERYTYPE_EVENT),
        0,
        "EVENT CreateQuery probe"
    );

    let q = h
        .create_query(D3DQUERYTYPE_EVENT)
        .expect("EVENT query is supported");
    assert_eq!(q.data_size(), 4, "EVENT result is a 4-byte BOOL");

    assert_eq!(q.status(0), 0, "a query never issued is complete");
    for flags in [0, D3DGETDATA_FLUSH] {
        assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");
        wait_for_event(&q, flags);
    }
}

#[test]
fn occlusion_query_counts_visible_pixels() {
    // The result is the samples the draws inside the span produced, so a quad
    // covering the frame counts the frame's pixels. `query.flushImmediate` is
    // pinned false rather than inherited: the immediate answer is a stub that
    // reports every span fully visible, and a run that turned it on would
    // satisfy a loose assertion without a single slot being summed.
    let h = Harness::with_config("query.flushImmediate=false");
    let dims = h.dims();
    let Some(q) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    arm_for_counting_draws(&h);

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(h.clear_target(0xFF00_0000), 0);
    assert_eq!(q.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
    draw_full_frame(&h, "visible draw");
    assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");
    assert_eq!(h.end_scene(), 0);
    assert_eq!(h.present(), 0);

    assert_full_frames(
        occlusion_count(&q, "the visible span"),
        1,
        dims,
        "a quad covering the frame",
    );
}

#[test]
fn status_only_occlusion_poll_reports_readiness_and_flushes() {
    let h = Harness::with_config("query.flushImmediate=false");
    let dims = h.dims();
    let Some(q) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    arm_for_counting_draws(&h);

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(h.clear_target(0xFF00_0000), 0);
    assert_eq!(q.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
    draw_full_frame(&h, "the counted draw");
    assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");
    assert_eq!(h.end_scene(), 0);

    let status_only = q.status(0);
    let (buffered, _) = q.data_u32(0);
    assert_eq!(status_only, 1, "status-only poll before submission");
    assert_eq!(status_only, buffered, "both poll forms report readiness");

    assert_eq!(
        q.status(D3DGETDATA_FLUSH),
        0,
        "status-only FLUSH submits the pending query"
    );
    let (ready, count) = q.data_u32(0);
    assert_eq!(ready, 0, "the submitted query is ready");
    assert_full_frames(
        count,
        1,
        dims,
        "the query made ready by the status-only FLUSH",
    );
}

#[test]
fn occlusion_query_counts_nothing_for_a_depth_occluded_draw() {
    // What a title acts on is the *visible* sample count: a draw whose every
    // sample fails the depth test contributes nothing, which is the whole
    // reason to issue the query. Two spans in one frame, the near one counting
    // a full frame, so the far one's zero is the depth test's answer rather
    // than a counter that never ran or a slot that was never summed.
    let h = Harness::create(&HarnessConfig {
        depth_format: Some(D3DFMT_D24S8),
        config_entries: "query.flushImmediate=false",
        ..HarnessConfig::default()
    });
    let dims = h.dims();
    let Some(near) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    let Some(far) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    arm_for_counting_draws(&h);
    assert_eq!(h.set_render_state(D3DRS_ZENABLE, 1), 0, "ZENABLE");
    assert_eq!(h.set_render_state(D3DRS_ZFUNC, D3DCMP_LESS), 0, "ZFUNC");

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(
        h.clear(D3DCLEAR_TARGET | D3DCLEAR_ZBUFFER, 0xFF00_0000, 1.0, 0),
        0,
        "clear colour and depth"
    );
    assert_eq!(
        near.issue(D3DISSUE_BEGIN),
        0,
        "Issue(BEGIN) for the near span"
    );
    draw_full_frame_at(&h, 0.5, "the near draw");
    assert_eq!(near.issue(D3DISSUE_END), 0, "Issue(END) for the near span");
    assert_eq!(
        far.issue(D3DISSUE_BEGIN),
        0,
        "Issue(BEGIN) for the far span"
    );
    draw_full_frame_at(&h, 0.9, "the far draw");
    assert_eq!(far.issue(D3DISSUE_END), 0, "Issue(END) for the far span");
    assert_eq!(h.end_scene(), 0);
    assert_eq!(h.present(), 0);

    assert_full_frames(
        occlusion_count(&near, "the near span"),
        1,
        dims,
        "a draw in front of the cleared depth",
    );
    assert_eq!(
        occlusion_count(&far, "the far span"),
        0,
        "a draw every sample of which fails the depth test counts no samples"
    );
}

#[test]
fn occlusion_query_flush_poll_stubs_the_count_under_flush_immediate() {
    // `query.flushImmediate=true` gives up the count to save the API-thread
    // time the spec-correct wait costs, and answers a `D3DGETDATA_FLUSH` poll
    // of a pending query with the permissive `u32::MAX` instead. The poll sits
    // inside the recording frame, before anything is submitted, so the query
    // is pending for certain and the stub is the only answer the arm can give.
    let h = Harness::with_config("query.flushImmediate=true");
    let Some(q) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    arm_for_counting_draws(&h);

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(h.clear_target(0xFF00_0000), 0);
    assert_eq!(q.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
    draw_full_frame(&h, "the draw the poll gives up counting");
    assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");

    assert_eq!(
        occlusion_count(&q, "the stubbed poll"),
        u32::MAX,
        "the immediate answer reports fully visible instead of the count"
    );
    assert_eq!(h.end_scene(), 0);
    assert_eq!(h.present(), 0);
}

#[test]
fn occlusion_query_counts_in_reported_pixels_under_the_scale() {
    // A game reads an occlusion count against the pixels it was told the
    // back buffer has: a lens flare fades by a disc's area in those pixels, a
    // threshold is stated in them. Under `render.scale` the rasterizer
    // produces fewer samples, so the count is scaled back up into the
    // reported space before the game reads it. A quad covering the whole
    // frame counts exactly the reported pixel count.
    //
    // Pins its own scale (a clean half, so the render extent is exact) rather
    // than inheriting the run's: at the identity there is nothing to convert,
    // and this has to fail in the ordinary `make test` if it regresses.
    let h = Harness::with_config("render.scale=0.5;query.flushImmediate=false");
    let (width, height) = h.dims();
    let Some(q) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    arm_for_counting_draws(&h);

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(h.clear_target(0xFF00_0000), 0);
    assert_eq!(q.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
    draw_full_frame(&h, "fullscreen draw");
    assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");
    assert_eq!(h.end_scene(), 0);
    assert_eq!(h.present(), 0);

    assert_eq!(
        occlusion_count(&q, "the scaled span"),
        width * height,
        "a fullscreen quad counts the reported pixels, not the rasterized samples"
    );
}

#[test]
fn timestamp_queries_are_not_advertised() {
    let h = Harness::new();
    for query_type in [
        D3DQUERYTYPE_TIMESTAMP,
        D3DQUERYTYPE_TIMESTAMPDISJOINT,
        D3DQUERYTYPE_TIMESTAMPFREQ,
    ] {
        assert_eq!(
            h.query_supported(query_type),
            D3DERR_NOTAVAILABLE,
            "unsupported timestamp probe {query_type}",
        );
        assert_eq!(
            h.try_create_query(query_type).err(),
            Some(D3DERR_NOTAVAILABLE),
            "unsupported timestamp creation {query_type}",
        );
    }
    for query_type in [D3DQUERYTYPE_EVENT, D3DQUERYTYPE_OCCLUSION] {
        assert_eq!(
            h.query_supported(query_type),
            0,
            "supported probe {query_type}"
        );
        assert!(
            h.try_create_query(query_type).is_ok(),
            "supported creation {query_type}"
        );
    }
}

#[test]
fn occlusion_count_survives_a_pass_split_between_begin_and_end() {
    // A `Clear` reaching a pass that an occlusion query is counting on ends
    // that pass, so every draw after it lands on a Metal encoder of its own.
    // A render encoder starts with visibility counting off, so the count has
    // to be re-armed on the new pass or the rest of the span reads as
    // occluded. `query.flushImmediate=false` so `GetData` reports the counted
    // result rather than the permissive stub the fence-only reading gets.
    let h = Harness::with_config("query.flushImmediate=false");
    let dims = h.dims();
    let Some(q) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    arm_for_counting_draws(&h);

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(h.clear_target(0xFF00_0000), 0);
    assert_eq!(q.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
    draw_full_frame(&h, "draw before the split");
    assert_eq!(h.clear_target(0xFF00_0000), 0, "clear splits the pass");
    draw_full_frame(&h, "draw after the split");
    assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");
    assert_eq!(h.end_scene(), 0);
    assert_eq!(h.present(), 0);

    assert_full_frames(
        occlusion_count(&q, "the split span"),
        2,
        dims,
        "a pass split inside the span",
    );
}

#[test]
fn occlusion_count_survives_a_render_target_round_trip_between_begin_and_end() {
    // A `Clear` is one way into a fresh pass inside a span; a render-target
    // change is the other, and the one a title takes when it renders a shadow
    // map or a reflection in the middle of the span it is measuring. Binding
    // another target ends the pass, and binding the first one back leaves the
    // next draw to open a pass of its own, which starts with visibility
    // counting off and has to be armed again.
    let h = Harness::with_config("query.flushImmediate=false");
    let dims = h.dims();
    // At the back buffer's own size, so the round trip changes the attachment
    // and nothing else: `SetRenderTarget` snaps the viewport to the target it
    // binds, and a target of another size would put a viewport restore in the
    // way of what this test is about.
    let offscreen = h.create_render_target(dims.0, dims.1, D3DFMT_X8R8G8B8);
    let back = h.back_buffer(0);
    let Some(q) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    arm_for_counting_draws(&h);

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(h.clear_target(0xFF00_0000), 0);
    assert_eq!(q.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
    draw_full_frame(&h, "draw before the round trip");
    assert_eq!(
        h.set_render_target(0, &offscreen),
        0,
        "bind the offscreen target"
    );
    assert_eq!(
        h.set_render_target(0, &back),
        0,
        "bind the back buffer back"
    );
    draw_full_frame(&h, "draw after the round trip");
    assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");
    assert_eq!(h.end_scene(), 0);
    assert_eq!(h.present(), 0);

    assert_full_frames(
        occlusion_count(&q, "the round-trip span"),
        2,
        dims,
        "a render-target round trip inside the span",
    );
}

#[test]
fn occlusion_count_survives_a_flush_between_begin_and_end() {
    // Reading a *closed* query with `D3DGETDATA_FLUSH` submits the frame
    // being recorded, which lands in the middle of the still-open query's
    // span: its two halves count into two different frames' slot arrays. The
    // span has to be cut at the boundary and reopened in the continuation, or
    // the sum reads against the wrong buffer.
    let h = Harness::with_config("query.flushImmediate=false");
    let dims = h.dims();
    let Some(closed) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    let Some(open) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    arm_for_counting_draws(&h);

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(h.clear_target(0xFF00_0000), 0);
    assert_eq!(closed.issue(D3DISSUE_BEGIN), 0);
    assert_eq!(closed.issue(D3DISSUE_END), 0);
    assert_eq!(open.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
    draw_full_frame(&h, "draw before the flush");
    // The blocking read of the closed query is what submits mid-span.
    assert_eq!(
        occlusion_count(&closed, "the closed query"),
        0,
        "a span with no draw in it counts nothing"
    );
    draw_full_frame(&h, "draw after the flush");
    assert_eq!(open.issue(D3DISSUE_END), 0, "Issue(END)");
    assert_eq!(h.end_scene(), 0);
    assert_eq!(h.present(), 0);

    assert_full_frames(
        occlusion_count(&open, "the flushed span"),
        2,
        dims,
        "a submit inside the span",
    );
}

/// Draw the wall a query's draw can hide behind, after clearing colour and depth.
fn clear_and_draw_wall(h: &Harness) {
    assert_eq!(
        h.clear(D3DCLEAR_TARGET | D3DCLEAR_ZBUFFER, 0xFF00_0000, 1.0, 0),
        0,
        "clear colour and depth"
    );
    draw_full_frame_at(h, 0.5, "the wall");
}

/// A harness with a depth buffer, set up for depth-tested counting draws.
fn depth_tested_harness() -> Harness {
    let h = Harness::create(&HarnessConfig {
        depth_format: Some(D3DFMT_D24S8),
        config_entries: "query.flushImmediate=false",
        ..HarnessConfig::default()
    });
    arm_for_counting_draws(&h);
    assert_eq!(h.set_render_state(D3DRS_ZENABLE, 1), 0, "ZENABLE");
    assert_eq!(h.set_render_state(D3DRS_ZFUNC, D3DCMP_LESS), 0, "ZFUNC");
    h
}

/// Count one query's draw behind the wall and another's in front of it.
fn count_behind_and_in_front(h: &Harness, hidden: &Query<'_>, visible: &Query<'_>) {
    assert_eq!(
        hidden.issue(D3DISSUE_BEGIN),
        0,
        "Issue(BEGIN) behind the wall"
    );
    draw_full_frame_at(h, 0.9, "the draw behind the wall");
    assert_eq!(hidden.issue(D3DISSUE_END), 0, "Issue(END) behind the wall");
    assert_eq!(visible.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN) in front");
    draw_full_frame_at(h, 0.1, "the draw in front of the wall");
    assert_eq!(visible.issue(D3DISSUE_END), 0, "Issue(END) in front");
}

/// Assert what [`count_behind_and_in_front`] counted.
fn assert_behind_and_in_front(hidden: &Query<'_>, visible: &Query<'_>, dims: (u32, u32)) {
    assert_eq!(
        occlusion_count(hidden, "the span behind the wall"),
        0,
        "a draw every sample of which fails the depth test counts no samples"
    );
    assert_full_frames(
        occlusion_count(visible, "the span in front of the wall"),
        1,
        dims,
        "a draw in front of the wall",
    );
}

#[test]
fn occlusion_queries_past_a_thousand_slots_count_what_they_drew() {
    // An engine that tests the bounds of every visible primitive issues
    // hundreds of queries a frame and then the few that decide how bright a
    // light's halo or flare is drawn. Those late queries answer from the
    // depth test like the first ones: one behind a wall counts nothing, one
    // in front of it the whole frame. A query that answered fully visible
    // here would draw its halo through the wall. 1,500 pairs take 3,000
    // slots, more than a frame's first buffer holds, so the buffer grows
    // under the slots already handed out.
    const FILLERS: usize = 1_500;

    let h = depth_tested_harness();
    let dims = h.dims();
    let fillers: Vec<Query<'_>> = (0..FILLERS)
        .map(|_| {
            h.create_query(D3DQUERYTYPE_OCCLUSION)
                .expect("OCCLUSION query should be supported")
        })
        .collect();
    let Some(hidden) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    let Some(visible) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    clear_and_draw_wall(&h);
    for q in &fillers {
        assert_eq!(q.issue(D3DISSUE_BEGIN), 0);
        assert_eq!(q.issue(D3DISSUE_END), 0);
    }
    count_behind_and_in_front(&h, &hidden, &visible);
    assert_eq!(h.end_scene(), 0);
    assert_eq!(h.present(), 0);

    assert_behind_and_in_front(&hidden, &visible, dims);
    assert_eq!(
        occlusion_count(&fillers[0], "the first filler"),
        0,
        "a query that saw no draw counts no samples"
    );
    assert_eq!(
        occlusion_count(&fillers[FILLERS - 1], "the last filler"),
        0,
        "a query that saw no draw counts no samples"
    );
}

/// Empty BEGIN/END pairs that fill more than one visibility buffer of any device's size.
///
/// Each pair takes two slots, so 17,000 pairs take 34,000: more than the
/// 32,768 a buffer holds on an Apple7 or later GPU and four times the 8,192
/// it holds elsewhere.
const PAIRS_PAST_A_FULL_BUFFER: usize = 17_000;

/// The name the workload child of `a_full_visibility_buffer_costs_one_pass_break` runs under.
const SPILL_CHILD_NAME: &str = "occlusion-spill.exe";

/// The log filter of that child: the visibility rows and the pass-break trace.
const SPILL_LOG_FILTER: &str = "warn,mtld3d::unix::visibility=debug,mtld3d::d3d9::passes=trace";

/// How long the child waits for its log to carry the rows of the frame it submitted.
const SPILL_LOG_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// One frame of queries that fills at least one visibility buffer, with a query open across.
///
/// `spanning` counts a draw before the fill and one after it, and the two
/// queries behind and in front of the wall come after the fill. Each counted
/// draw lies in front of every draw before it (the wall at 0.5, then 0.3,
/// 0.1 and 0.05), since each writes its depth over the whole frame. Returns
/// the slots the frame reserves: two per BEGIN/END pair, the passes after a
/// full buffer arming none since their first command is a Counting mode.
fn fill_a_visibility_buffer(
    h: &Harness,
    spanning: &Query<'_>,
    filler: &Query<'_>,
    behind_and_in_front: (&Query<'_>, &Query<'_>),
) -> usize {
    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    clear_and_draw_wall(h);
    assert_eq!(spanning.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN) across");
    draw_full_frame_at(h, 0.3, "the spanning query's draw before the fill");
    for _ in 0..PAIRS_PAST_A_FULL_BUFFER {
        assert_eq!(filler.issue(D3DISSUE_BEGIN), 0);
        assert_eq!(filler.issue(D3DISSUE_END), 0);
    }
    count_behind_and_in_front(h, behind_and_in_front.0, behind_and_in_front.1);
    draw_full_frame_at(h, 0.05, "the spanning query's draw after the fill");
    assert_eq!(spanning.issue(D3DISSUE_END), 0, "Issue(END) across");
    assert_eq!(h.end_scene(), 0);
    assert_eq!(h.present(), 0);
    1 + 2 * PAIRS_PAST_A_FULL_BUFFER + 2 + 2 + 1
}

#[test]
fn occlusion_queries_past_a_full_visibility_buffer_count_what_they_drew() {
    // A frame has no slot limit. Once a buffer of the device's size is full
    // the frame continues in another after a pass break, and a query open
    // across the break counts every draw on both sides of it that passes the
    // depth test: its own draw before the break in the first buffer, and the
    // in-front query's draw and its own second draw in the next, three full
    // frames in all. Queries begun in the later buffer answer from the depth
    // test like any other.
    let h = depth_tested_harness();
    let dims = h.dims();
    let query = || {
        h.create_query(D3DQUERYTYPE_OCCLUSION)
            .expect("OCCLUSION query should be supported")
    };
    let (spanning, filler, hidden, visible) = (query(), query(), query(), query());

    fill_a_visibility_buffer(&h, &spanning, &filler, (&hidden, &visible));

    assert_behind_and_in_front(&hidden, &visible, dims);
    assert_full_frames(
        occlusion_count(&spanning, "the span open across the full buffer"),
        3,
        dims,
        "one passing draw before the break and two after it",
    );
    assert_eq!(
        occlusion_count(&filler, "the last filler"),
        0,
        "a query that saw no draw counts no samples"
    );
}

#[test]
fn a_full_visibility_buffer_costs_one_pass_break() {
    if running_as(SPILL_CHILD_NAME) {
        spill_workload();
        return;
    }
    // The rows are counted from the log, so the workload runs alone in a log
    // directory of its own.
    run_in_private_log_child(
        SPILL_CHILD_NAME,
        "query::a_full_visibility_buffer_costs_one_pass_break",
        SPILL_LOG_FILTER,
    );
}

/// Fill visibility buffers in one frame and count the buffers it moved past and the breaks.
///
/// The frame moves past each full buffer once, and each time ends the pass
/// open then, with the break's own trace row, and no other pass break.
fn spill_workload() {
    let h = depth_tested_harness();
    let query = || {
        h.create_query(D3DQUERYTYPE_OCCLUSION)
            .expect("OCCLUSION query should be supported")
    };
    let (spanning, filler, hidden, visible) = (query(), query(), query(), query());
    let slots = fill_a_visibility_buffer(&h, &spanning, &filler, (&hidden, &visible));
    occlusion_count(&spanning, "the span open across the full buffer");

    let deadline = std::time::Instant::now() + SPILL_LOG_WAIT;
    let (spills, breaks) = loop {
        let spills = logged_lines(" slots: continuing in buffer ");
        let breaks = logged_lines("caller=visibility_buffer_full");
        if (!spills.is_empty() && spills.len() == breaks.len())
            || std::time::Instant::now() >= deadline
        {
            break (spills, breaks);
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let buffer_slots: usize = spills
        .first()
        .and_then(|line| line.split(" full at ").nth(1))
        .and_then(|rest| rest.split(' ').next())
        .and_then(|count| count.parse().ok())
        .expect("a full-buffer row names the buffer's slots");
    assert_eq!(
        spills.len(),
        (slots - 1) / buffer_slots,
        "one row per buffer filled: {slots} slots in buffers of {buffer_slots}"
    );
    assert_eq!(
        breaks.len(),
        spills.len(),
        "one pass break per full buffer: {breaks:?}"
    );
}

#[test]
fn an_end_with_no_begin_counts_nothing() {
    // `Issue(D3DISSUE_END)` on an occlusion query that was never begun opens
    // and closes an empty span: no draw is inside it, so it counts nothing.
    // Another query of the same frame counts a full frame first, so a span
    // that read the frame's slots from the start would report that frame.
    let h = Harness::with_config("query.flushImmediate=false");
    let dims = h.dims();
    let Some(counted) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    let Some(unbegun) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    arm_for_counting_draws(&h);

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(h.clear_target(0xFF00_0000), 0);
    assert_eq!(counted.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
    draw_full_frame(&h, "the draw the other query counts");
    assert_eq!(counted.issue(D3DISSUE_END), 0, "Issue(END)");
    assert_eq!(unbegun.issue(D3DISSUE_END), 0, "Issue(END) with no BEGIN");
    assert_eq!(h.end_scene(), 0);
    assert_eq!(h.present(), 0);

    assert_full_frames(
        occlusion_count(&counted, "the counted span"),
        1,
        dims,
        "a quad covering the frame",
    );
    assert_eq!(
        occlusion_count(&unbegun, "the span END alone made"),
        0,
        "an END with no BEGIN closes an empty span"
    );
}

#[test]
fn a_second_end_keeps_the_count_of_the_first() {
    // A second `Issue(D3DISSUE_END)` on a span already closed has no span to
    // close. The query keeps the result of the span the first END closed, so
    // a frame drawn once inside it counts once.
    let h = Harness::with_config("query.flushImmediate=false");
    let dims = h.dims();
    let Some(q) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    arm_for_counting_draws(&h);

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(h.clear_target(0xFF00_0000), 0);
    assert_eq!(q.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
    draw_full_frame(&h, "the counted draw");
    assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");
    assert_eq!(q.issue(D3DISSUE_END), 0, "a second Issue(END)");
    assert_eq!(h.end_scene(), 0);
    assert_eq!(h.present(), 0);

    assert_full_frames(
        occlusion_count(&q, "the span ended twice"),
        1,
        dims,
        "the span the first END closed",
    );
}

/// The name the workload child of `a_flush_wait_on_a_sent_end_submits_nothing_more` runs under.
const FLUSH_WAIT_CHILD_NAME: &str = "occlusion-flush-wait.exe";

/// The log filter of that child: retired frame command buffers and the present wait policy.
const FLUSH_WAIT_LOG_FILTER: &str = "warn,mtld3d::unix::command=debug,mtld3d::unix::present=debug";

/// The frames each device of that child submits.
///
/// Two Presents, the read of the END still being recorded, and the flush of
/// its release.
const FLUSH_WAIT_FRAMES: usize = 4;

/// How long a workload child's log has to stay unchanged before its retired buffers are counted.
const RETIRE_LOG_QUIET: std::time::Duration = std::time::Duration::from_secs(1);

/// The name the workload child of `an_event_end_right_after_present_submits_nothing` runs under.
const END_AFTER_PRESENT_CHILD_NAME: &str = "event-end-after-present.exe";

/// The log filter of that child: retired frame command buffers.
const END_AFTER_PRESENT_LOG_FILTER: &str = "warn,mtld3d::unix::command=debug";

/// The frames each device of that child submits: two Presents and the flush of its release.
const END_AFTER_PRESENT_FRAMES: usize = 3;

#[test]
fn a_flush_wait_on_a_sent_end_submits_nothing_more() {
    if running_as(FLUSH_WAIT_CHILD_NAME) {
        flush_wait_workload();
        return;
    }
    // The submissions are counted from the frame command buffers the log
    // records, so the workload runs alone in a log directory of its own.
    run_in_private_log_child(
        FLUSH_WAIT_CHILD_NAME,
        "query::a_flush_wait_on_a_sent_end_submits_nothing_more",
        FLUSH_WAIT_LOG_FILTER,
    );
}

/// Run the same frames on two devices; only one reads a query whose END was sent mid-frame.
///
/// A `D3DGETDATA_FLUSH` read of a query whose END rode a frame already handed
/// over waits for that frame alone, so it adds no submission: both devices
/// retire the same number of frame command buffers. A read of a query whose
/// END is still in the recording frame submits that frame first, and both
/// devices make that read, so it adds one submission to each. Both reads
/// answer with the count without a Present.
fn flush_wait_workload() {
    let reader = Harness::with_config("query.flushImmediate=false;query.eventImmediate=false");
    let control = Harness::with_config("query.flushImmediate=false;query.eventImmediate=false");
    for (h, reads_sent) in [(&reader, true), (&control, false)] {
        let dims = h.dims();
        let Some(sent) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
            panic!("OCCLUSION query should be supported");
        };
        let Some(unsent) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
            panic!("OCCLUSION query should be supported");
        };
        let fence = h
            .create_query(D3DQUERYTYPE_EVENT)
            .expect("EVENT query is supported");
        arm_for_counting_draws(h);

        assert!(h.pump(), "WM_QUIT");
        assert_eq!(h.begin_scene(), 0);
        assert_eq!(h.clear_target(0xFF00_0000), 0);
        assert_eq!(sent.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
        draw_full_frame(h, "the draw of the span the Present sends");
        assert_eq!(sent.issue(D3DISSUE_END), 0, "Issue(END)");
        assert_eq!(h.end_scene(), 0);
        assert_eq!(fence.issue(D3DISSUE_END), 0, "Issue(END) of the fence");
        assert_eq!(h.present(), 0);
        // Wait for the presented frame to retire without submitting anything:
        // the fence rode that frame, so a poll without FLUSH only reads
        // retirement. With nothing in flight afterwards, no barrier drain
        // puts the present wait policy back for the read below.
        wait_for_event(&fence, 0);
        std::thread::sleep(std::time::Duration::from_millis(50));

        assert_eq!(h.begin_scene(), 0);
        assert_eq!(h.clear_target(0xFF00_0000), 0);
        draw_full_frame(h, "a draw of the frame being recorded");
        if reads_sent {
            assert_full_frames(
                occlusion_count(&sent, "the span a Present sent"),
                1,
                dims,
                "a quad covering the frame",
            );
            // The read hurried presentation for its wait and nothing was in
            // flight to drain; the hurry has to end with the read, or every
            // later present copies its frame instead of waiting for the last.
            let policies = logged_lines(": wait policy ");
            assert!(
                policies
                    .iter()
                    .any(|line| line.ends_with("SnapshotPending")),
                "the read of a sent END hurries presentation: {policies:?}"
            );
            assert!(
                policies
                    .last()
                    .is_some_and(|line| line.ends_with("WaitForCommit")),
                "the read of a sent END leaves the present wait policy hurried: {policies:?}"
            );
        }
        assert_eq!(unsent.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
        draw_full_frame(h, "the draw of the span still being recorded");
        assert_eq!(unsent.issue(D3DISSUE_END), 0, "Issue(END)");
        assert_full_frames(
            occlusion_count(&unsent, "the span in the recording frame"),
            1,
            dims,
            "a quad covering the frame, read without a Present",
        );
        assert_eq!(h.end_scene(), 0);
        assert_eq!(h.present(), 0);
    }
    drop(reader);
    drop(control);

    let counts = settled_frame_buffer_counts(FLUSH_WAIT_FRAMES);
    assert_eq!(
        counts[0], counts[1],
        "both devices retire as many frame command buffers: the read of a sent END \
         submits nothing"
    );
}

#[test]
fn an_event_end_right_after_present_submits_nothing() {
    if running_as(END_AFTER_PRESENT_CHILD_NAME) {
        end_after_present_workload();
        return;
    }
    // The submissions are counted from the frame command buffers the log
    // records, so the workload runs alone in a log directory of its own.
    run_in_private_log_child(
        END_AFTER_PRESENT_CHILD_NAME,
        "query::an_event_end_right_after_present_submits_nothing",
        END_AFTER_PRESENT_LOG_FILTER,
    );
}

/// Run the same frames on two devices; only one polls an EVENT END issued right after `Present`.
///
/// With nothing recorded between the `Present` and the END, every command
/// before the END rode the presented frame or an earlier one, so polling the
/// END to completion waits for the presented frame and submits nothing: both
/// devices retire the same number of frame command buffers. An END fenced on
/// the empty frame being recorded would have its first poll submit that frame,
/// one more frame command buffer on the polling device. Both devices bind the
/// back buffer with `SetRenderTarget`, so every swap re-asserts that binding
/// into the new frame, and those records must not count as recorded.
fn end_after_present_workload() {
    let poller = Harness::with_config("query.eventImmediate=false");
    let control = Harness::with_config("query.eventImmediate=false");
    for (h, polls) in [(&poller, true), (&control, false)] {
        let fence = h
            .create_query(D3DQUERYTYPE_EVENT)
            .expect("EVENT query is supported");
        arm_for_counting_draws(h);
        let back_buffer = h.back_buffer(0);
        assert_eq!(
            h.set_render_target(0, &back_buffer),
            0,
            "SetRenderTarget(0, back buffer)"
        );
        for frame in 0..2 {
            assert!(h.pump(), "WM_QUIT");
            assert_eq!(h.begin_scene(), 0);
            assert_eq!(h.clear_target(0xFF00_0000), 0);
            draw_full_frame(h, "the frame's draw");
            assert_eq!(h.end_scene(), 0);
            assert_eq!(h.present(), 0);
            if polls && frame == 0 {
                assert_eq!(
                    fence.issue(D3DISSUE_END),
                    0,
                    "Issue(END) right after Present"
                );
                wait_for_event(&fence, D3DGETDATA_FLUSH);
            }
        }
    }
    drop(poller);
    drop(control);

    let counts = settled_frame_buffer_counts(END_AFTER_PRESENT_FRAMES);
    assert_eq!(
        counts[0], counts[1],
        "both devices retire as many frame command buffers: polling an END issued right \
         after Present submits nothing"
    );
}

/// The frame command buffers each of a workload child's two devices retired, once settled.
///
/// A device's last retire lines can land after it is gone, so the counts are
/// read once both queues have retired at least `frames` frame command buffers
/// and [`RETIRE_LOG_QUIET`] has passed with no further line.
fn settled_frame_buffer_counts(frames: usize) -> Vec<usize> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let mut last: Vec<usize> = Vec::new();
    let mut since = std::time::Instant::now();
    loop {
        let counts: Vec<usize> = retired_frame_buffers()
            .values()
            .map(BTreeSet::len)
            .collect();
        if counts != last {
            last.clone_from(&counts);
            since = std::time::Instant::now();
        }
        let complete = counts.len() == 2 && counts.iter().all(|&n| n >= frames);
        if complete && since.elapsed() >= RETIRE_LOG_QUIET {
            return counts;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "both devices retire at least {frames} frame command buffers: {counts:?}"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// The frame command buffers this process's log saw retire, as sequence numbers per queue.
fn retired_frame_buffers() -> BTreeMap<String, BTreeSet<String>> {
    let mut per_queue: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for line in logged_lines("command-buffer buffer=") {
        if !line.contains(" role=frame ") {
            continue;
        }
        let field = |key: &str| {
            line.split_whitespace()
                .find_map(|word| word.strip_prefix(key))
                .map(str::to_owned)
        };
        let (Some(queue), Some(seq)) = (field("queue="), field("seq=")) else {
            continue;
        };
        per_queue.entry(queue).or_default().insert(seq);
    }
    per_queue
}

#[test]
fn an_ended_span_is_finalized_by_the_reset_that_flushes_its_frame() {
    // A resizing `Reset` flushes the frame the application is recording,
    // which is the frame carrying the last `Issue(END)` before it, waits for
    // the GPU, and then takes the visibility pool down. The count has to be
    // summed out of that pool while it is still there: a query left `Pending`
    // is one the application still holds, and every later `GetData` for it
    // answers `S_FALSE`. Under `query.flushImmediate=false` that makes the
    // blocking arm a poll loop with no end, which is why the key is pinned
    // here rather than left at the permissive stub the default gives.
    let h = Harness::with_config("query.flushImmediate=false");
    let (width, height) = h.dims();
    let Some(q) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    arm_for_counting_draws(&h);

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(h.clear_target(0xFF00_0000), 0);
    assert_eq!(q.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
    draw_full_frame(&h, "the counted draw");
    assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");
    assert_eq!(h.end_scene(), 0);
    // No Present: the Reset's own flush is what submits the counting frame,
    // so the span is queued after that frame's intake has already run.
    assert_eq!(
        h.reset(width / 2, height / 2),
        0,
        "resize Reset must succeed"
    );

    let count = occlusion_count(&q, "the span the Reset flushed");
    let expected = width * height;
    assert!(
        count.abs_diff(expected) <= expected / 100,
        "the span counted its draw against the pre-Reset target \
         (~{expected} samples), got {count}"
    );
}

#[test]
fn occlusion_count_survives_a_reset_between_begin_and_end() {
    // A resizing `Reset` waits for the GPU and then takes the visibility pool
    // down, in the middle of a span the application left open across it. That
    // is the cut a submit boundary makes, so the span has to continue in the
    // frame after the `Reset`: a query the `Reset` forgot arms no pass there,
    // and its `Issue(END)` builds a slot range out of the frame that is gone,
    // answering with one frame's count or with a zero that reads as full
    // occlusion. A same-size `Reset` keeps the pool and its span is the
    // submit-boundary case above.
    let h = Harness::with_config("query.flushImmediate=false");
    let (width, height) = h.dims();
    let Some(q) = h.create_query(D3DQUERYTYPE_OCCLUSION) else {
        panic!("OCCLUSION query should be supported");
    };
    arm_for_counting_draws(&h);

    assert!(h.pump(), "WM_QUIT");
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(h.clear_target(0xFF00_0000), 0);
    assert_eq!(q.issue(D3DISSUE_BEGIN), 0, "Issue(BEGIN)");
    draw_full_frame(&h, "the draw before the Reset");
    assert_eq!(h.end_scene(), 0);
    // No Present: the flush the `Reset` performs is what submits the frame
    // carrying the first half of the span.
    assert_eq!(
        h.reset(width / 2, height / 2),
        0,
        "resize Reset must succeed"
    );
    let (reset_width, reset_height) = h.dims();

    // `Reset` restores the device to its state defaults, the fixed-function
    // setup the counted draw needs included.
    arm_for_counting_draws(&h);
    assert_eq!(h.begin_scene(), 0);
    assert_eq!(h.clear_target(0xFF00_0000), 0);
    draw_full_frame(&h, "the draw after the Reset");
    assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");
    assert_eq!(h.end_scene(), 0);
    assert_eq!(h.present(), 0);

    let expected = width * height + reset_width * reset_height;
    let count = occlusion_count(&q, "the span the Reset cut");
    assert!(
        count.abs_diff(expected) <= expected / 100,
        "both halves of the span counted, the second against the target the \
         Reset made (~{expected} samples), got {count}"
    );
}

/// A short EVENT read fills what was asked for and nothing past it.
///
/// D3D9 copies the result into the caller's buffer at the caller's size, so a
/// two-byte read takes the low half of the BOOL and leaves the rest of the
/// buffer as the caller left it.
#[test]
fn a_short_event_read_leaves_the_bytes_past_it_alone() {
    let h = Harness::with_config("query.eventImmediate=false");
    let q = h
        .create_query(D3DQUERYTYPE_EVENT)
        .expect("EVENT query is supported");
    assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");

    wait_for_event(&q, D3DGETDATA_FLUSH);

    let mut buf = [0xFFu8; 4];
    assert_eq!(
        q.data_bytes(&mut buf[..2], D3DGETDATA_FLUSH),
        0,
        "2-byte read"
    );
    assert_eq!(
        u16::from_le_bytes([buf[0], buf[1]]),
        1,
        "the low half of the BOOL is the signalled value",
    );
    assert_eq!(
        [buf[2], buf[3]],
        [0xFF, 0xFF],
        "bytes past the requested size were modified",
    );
}

/// An EVENT query gates reuse of a buffer a queued draw still reads.
///
/// This is the fence's whole purpose: a title recycles dynamic vertex storage
/// behind it, so reporting completion early hands back a range a queued draw
/// is still reading. The buffer is `D3DPOOL_DEFAULT | D3DUSAGE_DYNAMIC`, whose
/// pages the GPU reads directly, and the refill takes `D3DLOCK_NOOVERWRITE`,
/// which writes in place. Answering the poll before the draw retires puts the
/// second colour under the first draw.
fn event_gates_buffer_reuse(flags: u32) {
    const DRAWN: u32 = 0xFF00_FF00;
    const REFILL: u32 = 0xFFFF_0000;
    const BACKGROUND: u32 = 0xFF00_00FF;

    let h = Harness::with_config("query.eventImmediate=false");
    let stride = u32::try_from(size_of::<PosColorVertex>()).expect("stride fits u32");
    let vb = h.create_vertex_buffer(
        stride * 6,
        D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
        D3DFVF_XYZ | D3DFVF_DIFFUSE,
        D3DPOOL_DEFAULT,
    );
    arm_for_counting_draws(&h);
    assert_eq!(h.set_stream_source(0, &vb, 0, stride), 0, "SetStreamSource");

    let quad = |color: u32| {
        let mut q = FULL_FRAME_QUAD;
        for v in &mut q {
            v.color = color;
        }
        q
    };
    vb.lock(0, 0, D3DLOCK_DISCARD).write(&quad(DRAWN));

    let q = h
        .create_query(D3DQUERYTYPE_EVENT)
        .expect("EVENT query is supported");
    for (drawn, refill) in [(DRAWN, REFILL), (REFILL, DRAWN)] {
        assert_eq!(h.begin_scene(), 0, "BeginScene");
        assert_eq!(h.clear_target(BACKGROUND), 0, "Clear");
        assert_eq!(
            h.draw_primitive(D3DPT_TRIANGLELIST, 0, 2),
            0,
            "the draw whose vertices are about to be overwritten",
        );
        assert_eq!(h.end_scene(), 0, "EndScene");
        assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");

        // Poll without another API call that could submit the pending draw.
        // Bounded by wall clock rather than iterations, so a slow GPU cannot fail
        // it for being slow.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if q.status(flags) == 0 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the EVENT query never reported completion",
            );
            std::thread::yield_now();
        }

        // The fence said the GPU is done, so this range is the application's again.
        vb.lock(0, 0, D3DLOCK_NOOVERWRITE).write(&quad(refill));

        assert_eq!(
            h.read_pixel(320, 240),
            drawn,
            "the refill landed under a draw the fence said had finished",
        );
    }
}

#[test]
fn an_event_query_gates_reuse_of_a_buffer_a_draw_is_reading() {
    event_gates_buffer_reuse(0);
}

#[test]
fn an_event_query_flush_gates_buffer_reuse_without_present() {
    event_gates_buffer_reuse(D3DGETDATA_FLUSH);
}

/// Under `query.eventImmediate`, an EVENT poll answers completed at once.
///
/// The query is issued into the frame still being recorded, behind a queued
/// draw, and polled without Present: the spec-correct answer would be pending
/// until that frame retired, and the immediate one is TRUE on the first poll
/// whatever the flags.
#[test]
fn an_event_poll_under_event_immediate_answers_completed_at_once() {
    let h = Harness::with_config("query.eventImmediate=true");
    arm_for_counting_draws(&h);
    let q = h
        .create_query(D3DQUERYTYPE_EVENT)
        .expect("EVENT query is supported");
    for flags in [0, D3DGETDATA_FLUSH] {
        assert_eq!(h.begin_scene(), 0, "BeginScene");
        draw_full_frame(&h, "the draw the query is issued behind");
        assert_eq!(h.end_scene(), 0, "EndScene");
        assert_eq!(q.issue(D3DISSUE_END), 0, "Issue(END)");
        assert_eq!(
            q.data_u32(flags),
            (0, 1),
            "the first poll (flags {flags:#x}) answers D3D_OK with TRUE",
        );
    }
}

#[test]
fn event_reissue_and_reset_keep_retirement_order() {
    let h = Harness::with_config("query.eventImmediate=false");
    let q = h.create_query(D3DQUERYTYPE_EVENT).expect("EVENT supported");
    assert_eq!(h.clear_target(0xFF00_FF00), 0);
    assert_eq!(q.issue(D3DISSUE_END), 0);
    wait_for_event(&q, 0);

    assert_eq!(h.clear_target(0xFFFF_0000), 0);
    assert_eq!(
        q.issue(D3DISSUE_END),
        0,
        "reissue replaces the completed fence"
    );
    wait_for_event(&q, D3DGETDATA_FLUSH);
    assert_eq!(h.read_pixel(320, 240), 0xFFFF_0000);

    assert_eq!(h.clear_target(0xFF00_00FF), 0);
    assert_eq!(q.issue(D3DISSUE_END), 0);
    let (width, height) = h.dims();
    assert_eq!(h.reset(width / 2, height / 2), 0);
    assert_eq!(q.status(0), 0, "Reset retired the outstanding issue");
    assert_eq!(q.issue(D3DISSUE_END), 0, "issue after Reset");
    wait_for_event(&q, 0);
}
