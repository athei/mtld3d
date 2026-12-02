//! Unit tests for which runs a confirmation run decides and how it settles their regressed rows.

use std::path::PathBuf;

use super::*;
use crate::bench::compare::BenchReport;

fn row(metric: &str, change: &str, verdict: Verdict) -> Row {
    Row {
        metric: metric.to_owned(),
        base: "1".to_owned(),
        cand: "1".to_owned(),
        change: change.to_owned(),
        noise: "sigma 1%".to_owned(),
        verdict,
    }
}

/// A comparison of the benchmarks `benches`, each a name and its rows.
fn comparison(benches: Vec<(&str, Vec<Row>)>) -> Comparison {
    Comparison {
        header: Vec::new(),
        benches: benches
            .into_iter()
            .map(|(bench, rows)| BenchReport {
                bench: bench.to_owned(),
                rows,
            })
            .collect(),
        shapes: Vec::new(),
        notes: Vec::new(),
        warnings: Vec::new(),
    }
}

fn shape(changed: bool, accepted: bool) -> ShapeReport {
    ShapeReport {
        bench: "wow112".to_owned(),
        run: "bench_wow112.wow_112_busy_frame".to_owned(),
        summary: "5 passes".to_owned(),
        diff: if changed {
            vec!["pass 2 differs".to_owned()]
        } else {
            Vec::new()
        },
        accepted,
    }
}

const CHANGED: Verdict = Verdict::Changed {
    worse: true,
    accepted: false,
};

#[test]
fn only_a_run_that_fails_by_regressed_rows_alone_gets_a_confirmation_run() {
    let regressed = comparison(vec![(
        "api_call_cost",
        vec![
            row("perf.enc_ms", "+20%", Verdict::Regression),
            row("perf.gpu_ms", "-9%", Verdict::Improvement),
        ],
    )]);
    assert!(needs_confirmation(&regressed));

    let passed = comparison(vec![(
        "api_call_cost",
        vec![row("perf.gpu_ms", "-9%", Verdict::Improvement)],
    )]);
    assert!(!needs_confirmation(&passed));

    // An exact count that changed fails as it is, regressed rows beside it or not.
    let exact = comparison(vec![(
        "api_call_cost",
        vec![
            row("perf.enc_ms", "+20%", Verdict::Regression),
            row("perf.draws_pf", "+1", CHANGED),
        ],
    )]);
    assert!(!needs_confirmation(&exact));
    let removed = comparison(vec![(
        "api_call_cost",
        vec![
            row("perf.enc_ms", "+20%", Verdict::Regression),
            row("perf.x", "", Verdict::Removed { accepted: false }),
        ],
    )]);
    assert!(!needs_confirmation(&removed));

    // So does a changed pass shape; an accepted one does not count.
    let mut shaped = comparison(vec![(
        "api_call_cost",
        vec![row("perf.enc_ms", "+20%", Verdict::Regression)],
    )]);
    shaped.shapes.push(shape(true, false));
    assert!(!needs_confirmation(&shaped));
    shaped.shapes[0] = shape(true, true);
    assert!(needs_confirmation(&shaped));
}

#[test]
fn a_regressed_row_counts_only_when_the_confirmation_run_regresses_it_too() {
    let first = comparison(vec![
        (
            "api_call_cost",
            vec![
                row("perf.enc_ms", "+20%", Verdict::Regression),
                row("perf.gpu_ms", "+15%", Verdict::Regression),
                row("perf.dev_frame_ms", "+9%", Verdict::Regression),
            ],
        ),
        (
            "buffers",
            vec![row("lock.overlap.p99", "+14%", Verdict::Regression)],
        ),
        (
            "wow112",
            vec![row("frame.p50", "-5%", Verdict::Improvement)],
        ),
    ]);
    let confirmation = comparison(vec![
        (
            "api_call_cost",
            vec![
                // Regressed again: confirmed.
                row("perf.enc_ms", "+18%", Verdict::Regression),
                // Moved the other way: not confirmed.
                row("perf.gpu_ms", "-12%", Verdict::Improvement),
                // Within the noise: not confirmed.
                row("perf.dev_frame_ms", "+1%", Verdict::Neutral),
            ],
        ),
        // `buffers` did not run again: its row is not confirmed either.
    ]);
    let settlement = settle(&first, &confirmation);
    let names = |rows: &[Settled]| {
        rows.iter()
            .map(|row| format!("{} {}", row.bench, row.metric))
            .collect::<Vec<_>>()
    };
    assert_eq!(names(&settlement.confirmed), ["api_call_cost perf.enc_ms"]);
    assert_eq!(
        names(&settlement.dropped),
        [
            "api_call_cost perf.gpu_ms",
            "api_call_cost perf.dev_frame_ms",
            "buffers lock.overlap.p99"
        ]
    );
    assert!(settlement.failed());
    assert_eq!(settlement.confirmed[0].first, "+20%");
    assert_eq!(settlement.confirmed[0].confirmation, "+18% (REGRESSION)");
    assert_eq!(settlement.dropped[0].confirmation, "-12% (improved)");
    assert_eq!(settlement.dropped[2].confirmation, "has no such row");

    let text = settlement.render(Path::new("/ab/confirm"));
    assert!(text.contains("== confirmation run: /ab/confirm"), "{text}");
    assert!(
        text.contains("confirmed: api_call_cost perf.enc_ms: first run +20%; confirmation run +18% (REGRESSION)"),
        "{text}"
    );
    assert!(
        text.contains("dropped, not regressed in the confirmation run: api_call_cost perf.gpu_ms"),
        "{text}"
    );
    assert!(
        text.contains("bench-ab: FAIL: 1 regressed rows confirmed, 3 dropped as unconfirmed"),
        "{text}"
    );
}

#[test]
fn a_confirmation_run_that_regresses_nothing_again_passes() {
    let first = comparison(vec![(
        "api_call_cost",
        vec![row("perf.enc_ms", "+20%", Verdict::Regression)],
    )]);
    // Its own regression of another row does not count: only the first run's rows are settled.
    let confirmation = comparison(vec![(
        "api_call_cost",
        vec![
            row("perf.enc_ms", "+2%", Verdict::Neutral),
            row("perf.gpu_ms", "+30%", Verdict::Regression),
        ],
    )]);
    let settlement = settle(&first, &confirmation);
    assert!(settlement.confirmed.is_empty());
    assert_eq!(settlement.dropped.len(), 1);
    assert!(!settlement.failed());
    let text = settlement.render(Path::new("/ab/confirm"));
    assert!(
        text.contains("bench-ab: PASS: 0 regressed rows confirmed, 1 dropped as unconfirmed"),
        "{text}"
    );

    // An exact count or a shape the confirmation run changes fails it as it would any run.
    let mut changed = comparison(vec![(
        "api_call_cost",
        vec![
            row("perf.enc_ms", "+2%", Verdict::Neutral),
            row("perf.draws_pf", "+1", CHANGED),
        ],
    )]);
    let settlement = settle(&first, &changed);
    assert!(settlement.confirmed.is_empty());
    assert!(settlement.failed());
    changed.benches[0].rows.pop();
    changed.shapes.push(shape(true, false));
    assert!(settle(&first, &changed).failed());
}

/// An A/B directory in a temporary directory whose base round 0 holds `files`, name and text.
fn ab_dir(tag: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mtld3d-bench-confirm-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let round = dir.join("base").join("0");
    fs::create_dir_all(&round).unwrap();
    for (name, text) in files {
        fs::write(round.join(format!("bench-{name}.metrics")), text).unwrap();
    }
    dir
}

#[test]
fn the_confirmation_run_selects_each_regressed_benchmark_by_its_test_once() {
    let dir = ab_dir(
        "filters",
        &[
            (
                "buffers",
                "meta buffers test bench_buffers::dynamic_buffer_churn\n",
            ),
            (
                "api_call_cost",
                "meta api_call_cost test bench_api_cost::api_call_cost\n",
            ),
            (
                "host_emit_synthetic_ff",
                "meta host_emit_synthetic_ff kind host\n",
            ),
        ],
    );
    let first = comparison(vec![
        (
            "api_call_cost",
            vec![
                row("perf.enc_ms", "+20%", Verdict::Regression),
                row("perf.gpu_ms", "+15%", Verdict::Regression),
            ],
        ),
        (
            "buffers",
            vec![row("lock.overlap.p99", "+14%", Verdict::Improvement)],
        ),
        (
            "host_emit_synthetic_ff",
            vec![row("emit.us_per_shader", "+9%", Verdict::Regression)],
        ),
    ]);
    let named = filters(&dir, &first).unwrap();
    assert_eq!(named, ["bench_api_cost::api_call_cost", HOST_ID]);
    fs::write(dir.join(CONFIRM_FILE), format!("{}\n", named.join("\n"))).unwrap();
    assert_eq!(read_filters(&dir).unwrap(), named);

    let reason = read_filters(&dir.join("base")).unwrap_err();
    assert!(reason.contains("names nothing to confirm"), "{reason}");
    fs::write(dir.join(CONFIRM_FILE), "\n").unwrap();
    assert!(
        read_filters(&dir)
            .unwrap_err()
            .contains("names no benchmark")
    );

    let untested = comparison(vec![(
        "buffers",
        vec![row("lock.overlap.p99", "+14%", Verdict::Regression)],
    )]);
    fs::write(
        dir.join("base").join("0").join("bench-buffers.metrics"),
        "meta buffers layer v1\n",
    )
    .unwrap();
    assert!(
        filters(&dir, &untested)
            .unwrap_err()
            .contains("no meta test line")
    );
    fs::remove_dir_all(dir).unwrap();
}

/// Write an A/B run of three rounds of one benchmark into `dir`, the candidate's frame `scale`d.
fn write_run(dir: &Path, scale: f64) {
    write_run_with_draws(dir, scale, 500.0);
}

/// [`write_run`] with the candidate drawing `cand_draws` a frame against the base's 500.
fn write_run_with_draws(dir: &Path, scale: f64, cand_draws: f64) {
    for round in 0..3 {
        let jitter = [0.0, 0.05, -0.05][round];
        for (leg, image, value, draws) in [
            ("base", "AAAA", 10.0 + jitter, 500.0),
            ("cand", "BBBB", (10.0 + jitter) * scale, cand_draws),
        ] {
            let round_dir = dir.join(leg).join(round.to_string());
            fs::create_dir_all(&round_dir).unwrap();
            let mut text = String::new();
            for (key, meta) in [
                ("test", "bench_frame_shape::wow_335a_busy_frame"),
                ("layer", "v1"),
                ("layer_image", image),
                ("arch", "i686"),
                ("profile", "production"),
                ("debug_assertions", "false"),
            ] {
                let _ = writeln!(text, "meta frame_shape {key} {meta}");
            }
            let _ = writeln!(text, "metric frame_shape frame.p50 {value} ms lower time");
            let _ = writeln!(
                text,
                "metric frame_shape perf.draws_pf {draws} count lower exact"
            );
            fs::write(round_dir.join("bench-frame_shape.metrics"), text).unwrap();
        }
    }
}

#[test]
fn the_final_report_says_a_confirmation_run_decides_and_labels_its_own_verdict() {
    let root =
        std::env::temp_dir().join(format!("mtld3d-bench-confirm-{}-judge", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let first = root.join("ab");
    let confirmation = first.join(CONFIRM_DIR);
    write_run(&first, 1.10);
    write_run(&confirmation, 1.0);
    let report = first.join("report.txt");
    let options = Options::default();

    // The first run regresses frame.p50 and names its benchmark for the confirmation run.
    assert_eq!(
        judge(&first, None, &options, Some(&report), None).unwrap(),
        ExitCode::from(1)
    );
    assert_eq!(
        read_filters(&first).unwrap(),
        ["bench_frame_shape::wow_335a_busy_frame"]
    );
    let text = fs::read_to_string(&report).unwrap();
    assert!(
        text.contains("bench-ab: 1 regressed rows; a confirmation run of bench_frame_shape::wow_335a_busy_frame decides"),
        "{text}"
    );

    // As `bench-compare` judges it again: no own report for the confirmation run.
    let compared = first.join("report-compare.txt");
    assert_eq!(
        judge(&confirmation, Some(&first), &options, Some(&compared), None).unwrap(),
        ExitCode::SUCCESS
    );
    assert!(!own_report(&confirmation).exists());
    let text = fs::read_to_string(&compared).unwrap();
    let first_verdict = text.find("bench-compare: FAIL").unwrap();
    let decides = text.find("a confirmation run of").unwrap();
    let on_its_own = text
        .find("confirmation run on its own: PASS: 1 benchmarks")
        .unwrap();
    let last = text
        .find("bench-ab: PASS: 0 regressed rows confirmed, 1 dropped as unconfirmed")
        .unwrap();
    assert!(
        first_verdict < decides && decides < on_its_own && on_its_own < last,
        "{text}"
    );
    assert!(
        text.contains("only the first run's regressed rows are settled"),
        "{text}"
    );
    // The one bare verdict line is the first run's, which the next line puts to a confirmation run.
    assert_eq!(text.matches("bench-compare: FAIL").count(), 1, "{text}");
    assert!(!text.contains("bench-compare: PASS"), "{text}");

    // As `bench-ab` runs it: the confirmation run keeps its own report beside it.
    let own = own_report(&confirmation);
    assert_eq!(
        judge(
            &confirmation,
            Some(&first),
            &options,
            Some(&report),
            Some(&own)
        )
        .unwrap(),
        ExitCode::SUCCESS
    );
    let own_text = fs::read_to_string(&own).unwrap();
    assert!(own_text.contains("bench-compare: PASS"), "{own_text}");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_first_run_with_every_failing_row_accepted_gets_no_confirmation_line() {
    let root = std::env::temp_dir().join(format!(
        "mtld3d-bench-confirm-{}-accepted",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let first = root.join("ab");
    let confirmation = first.join(CONFIRM_DIR);
    // The first run fails on an exact count alone, which ACCEPT settles.
    write_run_with_draws(&first, 1.0, 501.0);
    write_run(&confirmation, 1.0);
    let options = Options {
        accept: vec!["perf.draws_pf".to_owned()],
        ..Options::default()
    };
    let compared = first.join("report-compare.txt");
    assert_eq!(
        judge(&confirmation, Some(&first), &options, Some(&compared), None).unwrap(),
        ExitCode::SUCCESS
    );
    let text = fs::read_to_string(&compared).unwrap();
    assert!(text.contains("changed, accepted"), "{text}");
    assert!(!text.contains("a confirmation run of"), "{text}");
    assert!(
        text.contains("bench-ab: PASS: 0 regressed rows confirmed, 0 dropped as unconfirmed"),
        "{text}"
    );

    // Without the ACCEPT the exact change fails the first run, which no confirmation settles.
    let compared = first.join("report-compare-unaccepted.txt");
    assert_eq!(
        judge(
            &confirmation,
            Some(&first),
            &Options::default(),
            Some(&compared),
            None,
        )
        .unwrap(),
        ExitCode::from(1)
    );
    let text = fs::read_to_string(&compared).unwrap();
    assert!(text.contains("CHANGED (worse)"), "{text}");
    assert!(!text.contains("a confirmation run of"), "{text}");
    assert!(
        text.contains("bench-ab: FAIL: 0 regressed rows confirmed, 0 dropped as unconfirmed; a run failed on an exact count"),
        "{text}"
    );
    fs::remove_dir_all(root).unwrap();
}
