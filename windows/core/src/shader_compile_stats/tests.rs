//! Unit tests for the build counters and their burst debounce.
//!
//! `format_summary` is checked against exact strings so the fixed-column layout stays stable
//! across emits: all four buckets print with their VS and PS counts, zeros included, then the
//! pipelines with their time, the shared-body hits only when there are any, the key total and the
//! bodies, and the asynchronous tail with its skip causes only when it has something to say. The
//! `record*` methods round-trip through `poll_drain`, over two `CompileStats` at once too; a burst
//! of pipelines alone, of skips alone and of shared-body hits alone each drains, and an idle
//! encoder stays silent. Five tests walk `BurstTracker` through the zero state, arm, growth reset,
//! fire and disarm. No test needs a lock: the counters are owned, not shared.

use super::*;

/// Enough idle cycles for `poll_drain` to answer, given the fixed readings below.
const IDLE: u64 = 1000;

/// A snapshot of `[vs, ps]` libraries and `ms` per bucket, the time split evenly over them.
///
/// `pipelines` is how many there are and the milliseconds they took together.
fn built(libraries: [[u32; 2]; 4], ms: [u64; 4], pipelines: (u32, u64)) -> Snapshot {
    let mut snap = Snapshot::new();
    for (bucket, ([vs, ps], ms)) in ORDER.into_iter().zip(libraries.into_iter().zip(ms)) {
        let count = vs + ps;
        for _ in 0..vs {
            snap.add_library(
                bucket,
                &ShaderStage::Vertex,
                ms * 1_000_000 / u64::from(count),
            );
        }
        for _ in 0..ps {
            snap.add_library(
                bucket,
                &ShaderStage::Pixel,
                ms * 1_000_000 / u64::from(count),
            );
        }
    }
    let (count, ms) = pipelines;
    snap.add_pipelines(count, ms * 1_000_000);
    snap
}

/// Drain `stats` across one idle window starting at `start`, which must hold a burst.
fn drain(stats: &mut CompileStats, start: u64) -> Snapshot {
    assert!(
        stats.poll_drain(start, IDLE).is_none(),
        "the burst just armed"
    );
    stats
        .poll_drain(start + IDLE + 1, IDLE)
        .expect("burst idle long enough to emit")
}

#[test]
fn format_multi_bucket_orders_ff_sm1_sm2_sm3() {
    let snap = built(
        [[4, 8], [0, 0], [10, 20], [0, 0]],
        [204, 0, 1_020, 0],
        (9, 310),
    );
    assert_eq!(
        format_summary(&snap, "compiled", 156, 150),
        "shaders:   42 compiled in 1224ms (FF:   4 VS   8 PS, SM1:   0 VS   0 PS, \
         SM2:  10 VS  20 PS, SM3:   0 VS   0 PS,    9 pipelines in  310ms,   156 shaders \
         total,   150 bodies)"
    );
}

#[test]
fn format_single_bucket_still_names_it() {
    let snap = built([[0, 0], [0, 0], [0, 4], [0, 0]], [0, 0, 88, 0], (0, 0));
    assert_eq!(
        format_summary(&snap, "compiled", 157, 157),
        "shaders:    4 compiled in   88ms (FF:   0 VS   0 PS, SM1:   0 VS   0 PS, \
         SM2:   0 VS   4 PS, SM3:   0 VS   0 PS,    0 pipelines in    0ms,   157 shaders \
         total,   157 bodies)"
    );
}

#[test]
fn format_all_buckets_present() {
    let snap = built([[1, 0], [1, 1], [2, 1], [3, 1]], [1, 2, 3, 4], (12, 7));
    assert_eq!(
        format_summary(&snap, "compiled", 10, 10),
        "shaders:   10 compiled in   10ms (FF:   1 VS   0 PS, SM1:   1 VS   1 PS, \
         SM2:   2 VS   1 PS, SM3:   3 VS   1 PS,   12 pipelines in    7ms,    10 shaders \
         total,    10 bodies)"
    );
}

#[test]
fn format_pre_warmed_verb_substitutes_in_place() {
    let snap = built(
        [[4, 8], [0, 0], [10, 20], [0, 0]],
        [204, 0, 1_020, 0],
        (196, 12_345),
    );
    assert_eq!(
        format_summary(&snap, "pre-warmed", 42, 42),
        "shaders:   42 pre-warmed in 1224ms (FF:   4 VS   8 PS, SM1:   0 VS   0 PS, \
         SM2:  10 VS  20 PS, SM3:   0 VS   0 PS,  196 pipelines in 12345ms,    42 shaders \
         total,    42 bodies)"
    );
}

/// The shared-body count is left out at zero and printed, before the total, once it is not.
///
/// A shared key counts in its bucket with no time, so the leading count
/// stays one per key.
#[test]
fn shared_bodies_print_only_when_nonzero() {
    let mut stats = CompileStats::new();
    stats.record(
        CompileBucket::Ff,
        &ShaderStage::Vertex,
        Duration::from_millis(3),
    );
    let snap = drain(&mut stats, 100);
    assert_eq!(
        format_summary(&snap, "compiled", 1, 1),
        "shaders:    1 compiled in    3ms (FF:   1 VS   0 PS, SM1:   0 VS   0 PS, \
         SM2:   0 VS   0 PS, SM3:   0 VS   0 PS,    0 pipelines in    0ms,     1 shaders \
         total,     1 bodies)",
        "no shared body, no field"
    );
    stats.record(
        CompileBucket::Sm2,
        &ShaderStage::Pixel,
        Duration::from_millis(5),
    );
    stats.record_shared(CompileBucket::Sm2, &ShaderStage::Pixel);
    stats.record_shared(CompileBucket::Sm2, &ShaderStage::Pixel);
    let snap = drain(&mut stats, 5000);
    assert_eq!(
        format_summary(&snap, "compiled", 4, 2),
        "shaders:    3 compiled in    5ms (FF:   0 VS   0 PS, SM1:   0 VS   0 PS, \
         SM2:   0 VS   3 PS, SM3:   0 VS   0 PS,    0 pipelines in    0ms, \
         2 shaders shared a library,     4 shaders total,     2 bodies)"
    );
}

/// A shared-body hit alone is a burst of its own, counted in its bucket with no time.
#[test]
fn shared_body_burst_prints() {
    let mut stats = CompileStats::new();
    stats.record_shared(CompileBucket::Ff, &ShaderStage::Pixel);
    let snap = drain(&mut stats, 100);
    assert_eq!(snap.shared, 1);
    assert_eq!(snap.library_count(), 1);
    assert_eq!(snap.libraries, [[0, 1], [0, 0], [0, 0], [0, 0]]);
    assert_eq!(snap.library_ns, [[0; 2]; 4]);
}

#[test]
fn record_drain_round_trip() {
    let mut stats = CompileStats::new();

    stats.record(
        CompileBucket::Sm2,
        &ShaderStage::Vertex,
        Duration::from_millis(10),
    );
    stats.record(
        CompileBucket::Sm2,
        &ShaderStage::Pixel,
        Duration::from_millis(15),
    );
    stats.record(
        CompileBucket::Sm2,
        &ShaderStage::Pixel,
        Duration::from_millis(1),
    );
    stats.record(
        CompileBucket::Ff,
        &ShaderStage::Pixel,
        Duration::from_millis(2),
    );
    stats.record_pipeline(Duration::from_millis(7));

    let snap = drain(&mut stats, 100);
    assert_eq!(snap.libraries, [[0, 1], [0, 0], [1, 2], [0, 0]]);
    assert_eq!(
        snap.library_ns,
        [[0, 2_000_000], [0, 0], [10_000_000, 16_000_000], [0, 0]]
    );
    assert_eq!((snap.pipelines, snap.pipeline_ns), (1, 7_000_000));
    assert_eq!(snap.library_count(), 4);

    // Drained: nothing left to report.
    assert!(stats.poll_drain(100 + 2 * IDLE + 2, IDLE).is_none());
}

#[test]
fn two_encoders_do_not_see_each_others_compiles() {
    let mut first = CompileStats::new();
    let mut second = CompileStats::new();

    first.record(
        CompileBucket::Sm2,
        &ShaderStage::Vertex,
        Duration::from_millis(10),
    );
    second.record(
        CompileBucket::Ff,
        &ShaderStage::Vertex,
        Duration::from_millis(4),
    );
    second.record(
        CompileBucket::Sm3,
        &ShaderStage::Pixel,
        Duration::from_millis(6),
    );
    second.record_pipeline(Duration::from_millis(3));
    second.record_skipped_draw(SkipCause::Pipeline);

    let first_snap = drain(&mut first, 100);
    assert_eq!(
        first_snap.libraries,
        [[0, 0], [0, 0], [1, 0], [0, 0]],
        "only its own compile"
    );
    assert_eq!(
        first_snap.library_ns,
        [[0, 0], [0, 0], [10_000_000, 0], [0, 0]]
    );
    assert_eq!((first_snap.pipelines, first_snap.skipped), (0, [0, 0]));
    assert_eq!(first_snap.pipeline_ns, 0);

    // Draining the first leaves the second's counts untouched.
    let second_snap = drain(&mut second, 100);
    assert_eq!(second_snap.libraries, [[1, 0], [0, 0], [0, 0], [0, 1]]);
    assert_eq!(
        second_snap.library_ns,
        [[4_000_000, 0], [0, 0], [0, 0], [0, 6_000_000]]
    );
    assert_eq!((second_snap.pipelines, second_snap.skipped), (1, [0, 1]));
    assert_eq!(second_snap.pipeline_ns, 3_000_000);
}

/// A burst that builds pipelines and no library prints once the counts hold still.
///
/// The times add up before they round to milliseconds.
#[test]
fn pipeline_only_burst_prints() {
    let mut stats = CompileStats::new();
    stats.record_pipeline(Duration::from_micros(1_500));
    assert!(stats.poll_drain(100, IDLE).is_none(), "armed");
    stats.record_pipeline(Duration::from_micros(2_500));
    assert!(
        stats.poll_drain(100 + IDLE + 1, IDLE).is_none(),
        "a new pipeline restarts the idle window"
    );
    let snap = stats
        .poll_drain(100 + 2 * IDLE + 2, IDLE)
        .expect("a pipeline-only burst drains");
    assert_eq!(snap.pipelines, 2);
    assert_eq!(snap.library_count(), 0);
    assert_eq!(
        format_summary(&snap, "compiled", 7, 7),
        "shaders:    0 compiled in    0ms (FF:   0 VS   0 PS, SM1:   0 VS   0 PS, \
         SM2:   0 VS   0 PS, SM3:   0 VS   0 PS,    2 pipelines in    4ms,     7 shaders \
         total,     7 bodies)"
    );
    assert!(stats.poll_drain(100 + 3 * IDLE + 3, IDLE).is_none());
}

/// A burst that only skips draws prints, with its causes, once the counts hold still.
#[test]
fn skip_only_burst_prints() {
    let mut stats = CompileStats::new();
    stats.record_skipped_draw(SkipCause::Library);
    stats.record_skipped_draw(SkipCause::Pipeline);
    stats.record_skipped_draw(SkipCause::Library);
    let snap = drain(&mut stats, 100);
    assert_eq!(snap.skipped, [2, 1]);
    assert_eq!(
        format_summary(&snap, "compiled", 7, 7),
        "shaders:    0 compiled in    0ms (FF:   0 VS   0 PS, SM1:   0 VS   0 PS, \
         SM2:   0 VS   0 PS, SM3:   0 VS   0 PS,    0 pipelines in    0ms,     7 shaders \
         total,     7 bodies), 0 compiled async, 3 draws skipped (2 library, 1 pipeline)"
    );
}

/// An encoder that records nothing never answers, however long it is polled.
#[test]
fn idle_tracker_stays_silent() {
    let mut stats = CompileStats::new();
    for frame in 0..10 {
        assert!(stats.poll_drain(frame * IDLE * 2, IDLE).is_none());
    }
}

/// The asynchronous tail prints only when there is something to say, and draining zeroes it.
#[test]
fn async_counts_print_once_and_drain_to_zero() {
    let mut stats = CompileStats::new();
    stats.record(
        CompileBucket::Sm2,
        &ShaderStage::Vertex,
        Duration::from_millis(4),
    );
    stats.record(
        CompileBucket::Sm2,
        &ShaderStage::Pixel,
        Duration::from_millis(4),
    );
    stats.record_async_compile();
    stats.record_async_compile();
    stats.record_skipped_draw(SkipCause::Pipeline);
    let snap = drain(&mut stats, 100);
    assert_eq!(
        format_summary(&snap, "compiled", 2, 2),
        "shaders:    2 compiled in    8ms (FF:   0 VS   0 PS, SM1:   0 VS   0 PS, \
         SM2:   1 VS   1 PS, SM3:   0 VS   0 PS,    0 pipelines in    0ms,     2 shaders \
         total,     2 bodies), 2 compiled async, 1 draws skipped (0 library, 1 pipeline)"
    );
    stats.record(
        CompileBucket::Sm2,
        &ShaderStage::Vertex,
        Duration::from_millis(4),
    );
    let snap = drain(&mut stats, 5000);
    assert!(
        format_summary(&snap, "compiled", 3, 3).ends_with("3 shaders total,     3 bodies)"),
        "a drained tail does not come back"
    );
}

#[test]
fn burst_tracker_does_not_fire_while_zero() {
    let mut t = BurstTracker::new();
    assert!(!t.poll(0, 0, 1000));
    assert!(!t.poll(0, 5000, 1000));
}

#[test]
fn burst_tracker_arms_on_first_nonzero_then_holds_off_briefly() {
    let mut t = BurstTracker::new();
    // First nonzero observation arms the timer.
    assert!(!t.poll(1, 100, 1000));
    // Same count, only 500 cycles later: still within the idle window.
    assert!(!t.poll(1, 600, 1000));
}

#[test]
fn burst_tracker_fires_after_idle_threshold() {
    let mut t = BurstTracker::new();
    assert!(!t.poll(1, 100, 1000));
    assert!(t.poll(1, 1101, 1000));
}

#[test]
fn burst_tracker_growing_counts_reset_idle_window() {
    let mut t = BurstTracker::new();
    assert!(!t.poll(1, 100, 1000));
    // Count grew → reset.
    assert!(!t.poll(2, 600, 1000));
    // 500 cycles after reset, still inside.
    assert!(!t.poll(2, 1100, 1000));
    // Now past the idle threshold.
    assert!(t.poll(2, 1700, 1000));
}

#[test]
fn burst_tracker_disarms_after_emit() {
    let mut t = BurstTracker::new();
    assert!(!t.poll(1, 100, 1000));
    assert!(t.poll(1, 1500, 1000));
    // After the caller drains, the next observation is zero.
    assert!(!t.poll(0, 2000, 1000));
    // Subsequent burst arms freshly.
    assert!(!t.poll(1, 3000, 1000));
    assert!(t.poll(1, 4500, 1000));
}

/// A refusal of AIR is a burst of its own, and the line names it only when there was one.
#[test]
fn fallbacks_to_msl_print_only_when_nonzero() {
    let mut stats = CompileStats::new();
    stats.record_shader_fallback();
    stats.record_shader_fallback();
    stats.record_pipeline_fallback();
    let snap = drain(&mut stats, 100);
    assert_eq!(
        format_summary(&snap, "compiled", 4, 2),
        "shaders:    0 compiled in    0ms (FF:   0 VS   0 PS, SM1:   0 VS   0 PS, \
         SM2:   0 VS   0 PS, SM3:   0 VS   0 PS,    0 pipelines in    0ms, \
         2 shaders and 1 pipelines from MSL after a refusal of AIR,     4 shaders total,     2 bodies)"
    );
    stats.record_pipeline(Duration::ZERO);
    let snap = drain(&mut stats, 5000);
    assert!(!format_summary(&snap, "compiled", 4, 2).contains("refusal"));
}
