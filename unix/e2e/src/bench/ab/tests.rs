//! Unit tests for the A/B run order and the checks made after each run.

use super::*;
use crate::test_dir::TestDir;

fn spec(stamp: &str) -> LegSpec {
    LegSpec {
        wine: PathBuf::from("/wine"),
        prefix: PathBuf::from("/prefix"),
        stamp: stamp.to_owned(),
        config: None,
        dlls: None,
    }
}

fn file(text: &str) -> MetricsFile {
    metrics::parse(text, "b").expect("the fixture parses")
}

#[test]
fn the_host_rounds_come_first_then_an_unmeasured_round_then_each_round_in_both_legs() {
    let warmup = |group, leg| Step::Warmup { group, leg };
    let round = |group, round, leg| Step::Round { group, round, leg };
    let shape = |bench, leg| Step::Shape { bench, leg };
    let host = |round, leg| Step::Host { round, leg };
    let hosts = [
        host(0, Leg::Base),
        host(0, Leg::Cand),
        host(1, Leg::Cand),
        host(1, Leg::Base),
        host(2, Leg::Base),
        host(2, Leg::Cand),
    ];
    let rest = [
        warmup(0, Leg::Base),
        warmup(0, Leg::Cand),
        warmup(1, Leg::Base),
        warmup(1, Leg::Cand),
        round(0, 0, Leg::Base),
        round(0, 0, Leg::Cand),
        round(1, 0, Leg::Base),
        round(1, 0, Leg::Cand),
        round(0, 1, Leg::Cand),
        round(0, 1, Leg::Base),
        round(1, 1, Leg::Cand),
        round(1, 1, Leg::Base),
        round(0, 2, Leg::Base),
        round(0, 2, Leg::Cand),
        round(1, 2, Leg::Base),
        round(1, 2, Leg::Cand),
        shape(0, Leg::Base),
        shape(0, Leg::Cand),
        shape(1, Leg::Base),
        shape(1, Leg::Cand),
        shape(2, Leg::Base),
        shape(2, Leg::Cand),
    ];
    let order = schedule(2, 3, true, 3);
    assert_eq!(order[..6], hosts);
    assert_eq!(order[6..], rest);
    assert_eq!(schedule(2, 3, false, 3), rest);
}

#[test]
fn nothing_to_run_is_an_empty_schedule() {
    assert_eq!(schedule(0, 0, false, 5), [] as [Step; 0]);
}

fn bench(exe: &str, name: &str) -> Bench {
    Bench {
        exe: PathBuf::from(exe),
        name: name.to_owned(),
        id: format!("e2e::{name}"),
    }
}

#[test]
fn benchmarks_group_by_the_binary_that_carries_them() {
    let benches = [
        bench("/t/e2e.exe", "a::x"),
        bench("/t/other.exe", "b::y"),
        bench("/t/e2e.exe", "a::z"),
    ];
    assert_eq!(group_by_binary(&benches), [vec![0, 2], vec![1]]);
}

#[test]
fn a_round_fails_naming_each_benchmark_that_did_not_pass() {
    let (x, y) = (bench("/t/e2e.exe", "a::x"), bench("/t/e2e.exe", "a::y"));
    let benches = [&x, &y];
    let dir = Path::new("/ab/base/0");
    let passed = |name: &str| TestResult {
        name: name.to_owned(),
        verdict: Verdict::Passed,
    };
    assert!(check_verdicts(&benches, &[passed("a::x"), passed("a::y")], false, dir).is_ok());
    let failed = TestResult {
        name: "a::x".to_owned(),
        verdict: Verdict::Failed("Present: 0x8876086C".to_owned()),
    };
    let reason = check_verdicts(&benches, &[failed], true, dir).unwrap_err();
    assert!(
        reason.contains("e2e::a::x: Failed(\"Present: 0x8876086C\")"),
        "{reason}"
    );
    assert!(reason.contains("e2e::a::y: no result"), "{reason}");
    let reason =
        check_verdicts(&benches, &[passed("a::x"), passed("a::y")], true, dir).unwrap_err();
    assert!(reason.contains("the process failed"), "{reason}");
}

#[test]
fn each_file_goes_to_the_benchmark_it_names() {
    let (x, y) = (bench("/t/e2e.exe", "a::x"), bench("/t/e2e.exe", "a::y"));
    let benches = [&x, &y];
    let dir = Path::new("/ab/base/0");
    let named = |bench: &str, test: &str| {
        (
            PathBuf::from(format!("/ab/base/0/bench-{bench}.metrics")),
            metrics::parse(&format!("meta {bench} test {test}\n"), bench).unwrap(),
        )
    };
    let assigned = assign(
        &benches,
        vec![named("y", "a::y"), named("x", "a::x"), named("x2", "a::x")],
        dir,
    )
    .unwrap();
    let owners: Vec<usize> = assigned.iter().map(|(at, _, _)| *at).collect();
    assert_eq!(owners, [1, 0, 0]);

    let reason = assign(&benches, vec![named("x", "a::x")], dir).unwrap_err();
    assert!(reason.contains("e2e::a::y passed but wrote no"), "{reason}");
    let reason = assign(&benches, vec![named("z", "a::z")], dir).unwrap_err();
    assert!(
        reason.contains("written by a::z, which the round"),
        "{reason}"
    );
    let unnamed = (
        PathBuf::from("/ab/base/0/bench-x.metrics"),
        metrics::parse("meta x layer v1\n", "x").unwrap(),
    );
    let reason = assign(&benches, vec![unnamed], dir).unwrap_err();
    assert!(reason.contains("no meta test line"), "{reason}");
}

#[test]
fn the_run_directory_is_appended_as_the_last_log_dir() {
    let dir = Path::new("/ab/base/0");
    assert_eq!(
        run_config(
            "shaderCache.enable=false;log.dir=Z:/elsewhere",
            &spec("v1"),
            dir
        ),
        "shaderCache.enable=false;log.dir=Z:/elsewhere;log.dir=Z:/ab/base/0"
    );
    assert_eq!(run_config("", &spec("v1"), dir), "log.dir=Z:/ab/base/0");
}

#[test]
fn leg_config_replaces_shared_entries_and_keeps_the_run_log_directory() {
    let dir = Path::new("/ab/cand/0");
    let shared = "shaderCache.enable=false;shader.asyncCompile=false";
    let mut leg = spec("v1");
    assert_eq!(
        run_config(shared, &leg, dir),
        format!("{shared};log.dir=Z:/ab/cand/0")
    );
    leg.config = Some("shader.asyncCompile=true;log.dir=Z:/elsewhere".to_owned());
    assert_eq!(
        run_config(shared, &leg, dir),
        "shader.asyncCompile=true;log.dir=Z:/elsewhere;log.dir=Z:/ab/cand/0"
    );
    leg.config = Some(String::new());
    assert_eq!(run_config(shared, &leg, dir), "log.dir=Z:/ab/cand/0");
}

#[test]
fn a_run_must_report_its_legs_stamp_exactly() {
    let path = Path::new("/ab/base/0/bench-b.metrics");
    let good = file("meta b layer v0.11.0-3-g66e4114\n");
    assert!(check_stamp(path, &good, &spec("v0.11.0-3-g66e4114")).is_ok());

    let reason = check_stamp(path, &good, &spec("v0.11.0")).unwrap_err();
    assert!(
        reason.contains("loaded layer v0.11.0-3-g66e4114, the leg installed v0.11.0"),
        "{reason}"
    );

    let reason = check_stamp(path, &file("meta b arch x86\n"), &spec("v1")).unwrap_err();
    assert!(reason.contains("no meta layer line"), "{reason}");
}

#[test]
fn progress_shows_the_median_frame_when_there_is_one() {
    let path = Path::new("/ab/cand/1/bench-b.metrics");
    let with = file("metric b frame.p50 16.6667 ms lower time\n");
    assert_eq!(progress(path, &with), "b: frame.p50 16.667 ms");
    assert_eq!(progress(path, &file("")), "b: no frame.p50");
}

/// A leg with a fake Wine tree: a `wine` that prints `version`, and a `wineserver`.
///
/// The tree goes with the directory.
fn fake_wine(version: &str, server: &str) -> (TestDir, LegSpec) {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = TestDir::new("bench-ab");
    let wine = dir.join("wine");
    fs::write(&wine, format!("#!/bin/sh\necho '{version}'\n")).unwrap();
    fs::set_permissions(&wine, fs::Permissions::from_mode(0o755)).unwrap();
    fs::write(dir.join("wineserver"), server).unwrap();
    let leg = LegSpec {
        wine,
        prefix: dir.join("prefix"),
        stamp: "v1".to_owned(),
        config: None,
        dlls: None,
    };
    (dir, leg)
}

#[test]
fn both_legs_have_to_run_one_wine() {
    let (_base_dir, base) = fake_wine("wine-10.0", "server-a");
    let (_same_dir, same) = fake_wine("wine-10.0", "server-a");
    assert_eq!(
        check_wine(&base, &same).unwrap(),
        "wine-10.0, a wineserver per prefix, the same binary"
    );
    let shared = LegSpec {
        wine: base.wine.clone(),
        prefix: base.prefix.clone(),
        stamp: "v2".to_owned(),
        config: None,
        dlls: None,
    };
    assert_eq!(
        check_wine(&base, &shared).unwrap(),
        "wine-10.0, one Wine tree and one prefix, so one wineserver"
    );

    let (_version_dir, other_version) = fake_wine("wine-9.0", "server-a");
    let reason = check_wine(&base, &other_version).unwrap_err();
    assert!(
        reason.contains("different Wines: base wine-10.0"),
        "{reason}"
    );

    let (_server_dir, other_server) = fake_wine("wine-10.0", "server-b");
    let reason = check_wine(&base, &other_server).unwrap_err();
    assert!(reason.contains("different wineservers"), "{reason}");
}

#[test]
fn progress_falls_back_to_the_first_time_metric() {
    let path = Path::new("/ab/cand/1/bench-b.metrics");
    let host = file(
        "metric b shaders 10 count higher info\nmetric b emit.us_per_shader 12.5 us lower time\n",
    );
    assert_eq!(progress(path, &host), "b: emit.us_per_shader 12.500 us");
}

#[test]
fn the_host_benchmark_writes_into_the_round_and_reads_every_corpus() {
    let args = host_args(
        Path::new("/ab/base/0"),
        &[PathBuf::from("/a.bin"), PathBuf::from("/b c.bin")],
    );
    assert_eq!(args, ["--metrics", "/ab/base/0", "/a.bin", "/b c.bin"]);
    assert_eq!(host_args(Path::new("/d"), &[]), ["--metrics", "/d"]);
}

/// A fake `emit_corpus` running `script` with its arguments, and a round directory.
///
/// Both are in the directory and go with it.
fn fake_host(script: &str) -> (TestDir, PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = TestDir::new("bench-host");
    let exe = dir.join("emit_corpus");
    fs::write(&exe, format!("#!/bin/sh\n{script}\n")).unwrap();
    fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
    let round = dir.join("round");
    (dir, exe, round)
}

#[test]
fn a_host_run_reads_back_the_files_it_wrote() {
    let (_dir, exe, round) = fake_host(
        "[ \"$1\" = --metrics ] || exit 3\necho timing\n\
         printf 'meta host_emit_x kind host\\nmeta host_emit_x layer v1\\n\
         metric host_emit_x emit.us_per_shader 3.5 us lower time\\n' > \"$2/bench-host_emit_x.metrics\"",
    );
    let written = run_host(&exe, &[], &round, Duration::from_secs(10)).unwrap();
    assert_eq!(written.len(), 1);
    assert_eq!(written[0].1.meta["kind"], "host");
    assert!(check_stamp(&written[0].0, &written[0].1, &spec("v1")).is_ok());
    let log = fs::read_to_string(round.join(HOST_LOG)).unwrap();
    assert_eq!(log, "timing\n");
}

#[test]
fn a_host_run_that_fails_hangs_or_writes_nothing_is_an_error() {
    let (_dir, exe, round) = fake_host("echo 'emit failed' >&2\nexit 1");
    let reason = run_host(&exe, &[], &round, Duration::from_secs(10)).unwrap_err();
    assert!(reason.contains("ended with"), "{reason}");
    assert!(reason.contains("emit failed"), "{reason}");

    let (_dir, exe, round) = fake_host("exit 0");
    let reason = run_host(&exe, &[], &round, Duration::from_secs(10)).unwrap_err();
    assert!(reason.contains("wrote no bench-<name>.metrics"), "{reason}");

    let (_dir, exe, round) = fake_host("exec sleep 30");
    let reason = run_host(&exe, &[], &round, Duration::from_millis(200)).unwrap_err();
    assert!(reason.contains("ran longer than"), "{reason}");
}

#[test]
fn every_run_directory_links_the_one_staged_corpus() {
    let root = TestDir::new("bench-corpus");
    let staged = root.join("corpus");
    fs::create_dir_all(staged.join("game")).unwrap();
    fs::write(staged.join("game").join("mtld3d_shaders.bin"), b"cache").unwrap();
    let round = root.join("base").join("0");
    fs::create_dir_all(&round).unwrap();
    link_corpus(&staged, &round).unwrap();
    link_corpus(&staged, &round).unwrap();
    assert_eq!(
        fs::read(round.join("corpus").join("game").join("mtld3d_shaders.bin")).unwrap(),
        b"cache"
    );

    let other = root.join("cand").join("0");
    fs::create_dir_all(other.join("corpus")).unwrap();
    let reason = link_corpus(&staged, &other).unwrap_err();
    assert!(
        reason.contains("is not a link to the staged caches"),
        "{reason}"
    );
}

fn images(layer: &str, unix: &str) -> Images {
    Images {
        layer: layer.to_owned(),
        unix: unix.to_owned(),
    }
}

#[test]
fn a_shape_run_must_name_its_legs_stamp_and_the_images_its_rounds_loaded() {
    let log = Path::new("/ab/base/shape/e2e.b/e2e-42.log");
    let ran = Identity {
        layer: Some("v1".to_owned()),
        layer_image: Some("F708".to_owned()),
        unix_image: Some("EA96".to_owned()),
    };
    let timed = images("F708", "EA96");
    assert!(check_shape_build(log, &ran, &spec("v1"), Some(&timed)).is_ok());
    assert!(check_shape_build(log, &ran, &spec("v1"), None).is_ok());

    let reason = check_shape_build(log, &ran, &spec("v2"), Some(&timed)).unwrap_err();
    assert!(
        reason.contains("loaded layer v1, the leg installed v2"),
        "{reason}"
    );

    let reason =
        check_shape_build(log, &Identity::default(), &spec("v1"), Some(&timed)).unwrap_err();
    assert!(reason.contains("no d3d9.dll load line"), "{reason}");

    let reason =
        check_shape_build(log, &ran, &spec("v1"), Some(&images("F708", "0000"))).unwrap_err();
    assert!(
        reason.contains("mtld3d.so EA96, the leg's timed rounds F708 and 0000"),
        "{reason}"
    );

    // A layer that names no unix image matches rounds that wrote `unknown`.
    let old = Identity {
        unix_image: None,
        ..ran
    };
    assert!(check_shape_build(log, &old, &spec("v1"), Some(&images("F708", "unknown"))).is_ok());
}

#[test]
fn the_timed_rounds_record_the_benchmarks_and_each_legs_images() {
    let mut timed = Timed::default();
    let file_of = |image: &str| {
        file(&format!(
            "meta b layer v1\nmeta b layer_image {image}\nmeta b layer_unix_image U\n"
        ))
    };
    timed.note(
        &Leg::Base,
        Path::new("/ab/base/0/bench-wow112.metrics"),
        &file_of("B"),
    );
    timed.note(
        &Leg::Cand,
        Path::new("/ab/cand/0/bench-wow112.metrics"),
        &file_of("C"),
    );
    assert_eq!(timed.benches.iter().collect::<Vec<_>>(), ["wow112"]);
    assert_eq!(timed.images(&Leg::Base), Some(&images("B", "U")));
    assert_eq!(timed.images(&Leg::Cand), Some(&images("C", "U")));
    let fresh = Timed::default();
    assert_eq!(fresh.images(&Leg::Base), None);
}

/// A layer directory holding `files`, each a path and its contents.
fn layer_dir(files: &[(&str, &str)]) -> TestDir {
    let dir = TestDir::new("bench-ab-layers");
    for (file, contents) in files {
        let path = dir.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, contents).unwrap();
    }
    dir
}

const I686_D3D9: &str = "i386-windows/d3d9.dll";
const ARM64X_D3D9: &str = "aarch64-windows/d3d9.dll";

#[test]
fn a_layer_directory_needs_a_d3d9_dll_and_a_mtld3d_so() {
    let no_unix = layer_dir(&[(I686_D3D9, "pe-a")]);
    let reason = LayerFiles::read(&no_unix).unwrap_err();
    assert!(reason.contains("aarch64-unix/mtld3d.so"), "{reason}");
    let no_layer = layer_dir(&[(LAYER_UNIX, "so-a")]);
    let reason = LayerFiles::read(&no_layer).unwrap_err();
    assert!(reason.contains("holds no layer"), "{reason}");
}

#[test]
fn each_leg_has_to_load_the_layer_its_directory_holds() {
    let read = |files: &[(&str, &str)]| LayerFiles::read(&layer_dir(files)).unwrap();
    let base = read(&[(I686_D3D9, "pe-a"), (LAYER_UNIX, "so-a")]);
    let alike = read(&[(I686_D3D9, "pe-a"), (LAYER_UNIX, "so-a")]);
    let other = read(&[(I686_D3D9, "pe-b"), (LAYER_UNIX, "so-b")]);
    let same_images = (images("B", "U"), images("B", "U"));
    let two_images = (images("B", "U1"), images("C", "U2"));
    assert!(check_routing("i686", &base, &alike, &same_images.0, &same_images.1).is_ok());
    assert!(check_routing("i686", &base, &other, &two_images.0, &two_images.1).is_ok());

    // Two different builds, one image: a leg loaded the other's layer.
    let reason = check_routing(
        "i686",
        &base,
        &other,
        &images("B", "U1"),
        &images("B", "U2"),
    )
    .unwrap_err();
    assert!(
        reason.contains("two different d3d9.dll, but the legs loaded one image (B / B)"),
        "{reason}"
    );
    // One build, two images: a leg loaded a layer from outside its directory.
    let reason =
        check_routing("i686", &base, &alike, &images("B", "U"), &images("B", "V")).unwrap_err();
    assert!(
        reason.contains("one mtld3d.so, but the legs loaded two images (U / V)"),
        "{reason}"
    );
    // A binary whose `d3d9.dll` no directory holds.
    let reason =
        check_routing("x86_64", &base, &alike, &same_images.0, &same_images.1).unwrap_err();
    assert!(
        reason.contains("holds no aarch64-windows/d3d9.dll, which the x86_64"),
        "{reason}"
    );
}

#[test]
fn only_the_d3d9_dll_of_the_benchmark_binarys_arch_counts() {
    let read = |i686: &str, arm64x: &str| {
        let files = [(I686_D3D9, i686), (ARM64X_D3D9, arm64x), (LAYER_UNIX, "so")];
        LayerFiles::read(&layer_dir(&files)).unwrap()
    };
    // An ARM64X run whose two trees built different i686 pairs but one ARM64X pair.
    let base = read("i686-a", "arm64x");
    let cand = read("i686-b", "arm64x");
    let one = images("X", "U");
    assert!(check_routing("x86_64", &base, &cand, &one, &one).is_ok());
    // The same directories under the i686 binary: two builds, so two images.
    let reason = check_routing("i686", &base, &cand, &one, &one).unwrap_err();
    assert!(reason.contains("two different d3d9.dll"), "{reason}");
    // The other way round: one i686 pair, two ARM64X pairs.
    let base = read("i686", "arm64x-a");
    let cand = read("i686", "arm64x-b");
    assert!(check_routing("i686", &base, &cand, &one, &one).is_ok());
    let reason = check_routing("x86_64", &base, &cand, &one, &one).unwrap_err();
    assert!(reason.contains("two different d3d9.dll"), "{reason}");
    let two = (images("X1", "U"), images("X2", "U"));
    assert!(check_routing("x86_64", &base, &cand, &two.0, &two.1).is_ok());
}

#[test]
fn a_wrong_stamp_names_the_legs_layer_directory_when_it_has_one() {
    let path = Path::new("/ab/base/0/bench-b.metrics");
    let mut leg = spec("v2");
    let reason = check_stamp(path, &file("meta b layer v1\n"), &leg).unwrap_err();
    assert!(reason.contains("the prefix or the Wine tree"), "{reason}");
    leg.dlls = Some(PathBuf::from("/tree/layers/base"));
    let reason = check_stamp(path, &file("meta b layer v1\n"), &leg).unwrap_err();
    assert!(
        reason.contains("the leg's layer directory /tree/layers/base holds another build"),
        "{reason}"
    );
}

#[test]
fn a_filter_selects_the_host_emitter_the_way_filters_select_test_paths() {
    assert!(names_host("host"));
    assert!(names_host("emit_corpus"));
    assert!(names_host("host::emit"));
    assert!(!names_host("emissive"));
    assert!(!names_host("ghost"));
    assert!(!names_host("dynamic_buffer_churn"));
}

#[test]
fn a_selection_notes_each_unmatched_filter_once_and_needs_something_to_compare() {
    let patterns = |words: &[&str]| words.iter().map(|w| (*w).to_owned()).collect::<Vec<_>>();
    let churn = ["e2e::bench_buffers::dynamic_buffer_churn"];
    let notes = check_selection(
        &patterns(&[
            "dynamic_buffer_churn",
            "nope",
            "nope",
            "dynamic_buffer_churn",
        ]),
        &churn,
        false,
    )
    .unwrap();
    assert_eq!(notes, ["bench-ab: no benchmark matches \"nope\"; skipped"]);
    // The host emitter alone, when a filter names it and the run has it.
    assert_eq!(
        check_selection(&patterns(&["emit"]), &[], true),
        Ok(Vec::new())
    );
    // Host flags with filters that match nothing are nothing to compare.
    let reason = check_selection(&patterns(&["nope"]), &[], true).unwrap_err();
    assert!(reason.contains("no benchmark selected"), "{reason}");
    assert!(check_selection(&patterns(&["emissive"]), &[], true).is_err());
    // A filter naming the host emitter in a run without it matches nothing.
    assert!(check_selection(&patterns(&["host"]), &[], false).is_err());
    // The host filter is not reported unmatched when the run has the host emitter.
    assert_eq!(
        check_selection(&patterns(&["dynamic_buffer_churn", "host"]), &churn, true),
        Ok(Vec::new())
    );
}

#[test]
fn benchmark_children_override_hostile_inherited_environment() {
    for (log, fex) in [
        (Some("warn"), Some("1")),
        (Some("off"), None),
        (None, Some("")),
        (Some("mtld3d=off"), Some("0")),
    ] {
        let mut child = Command::new(std::env::current_exe().expect("test executable"));
        child.args([
            "--exact",
            "bench::ab::tests::benchmark_environment_fixture",
            "--ignored",
            "--nocapture",
        ]);
        for (key, inherited) in [("RUST_LOG", log), (FEX_FIXED_L1_TABLE.0, fex)] {
            if let Some(value) = inherited {
                child.env(key, value);
            } else {
                child.env_remove(key);
            }
        }
        let result = child
            .output()
            .expect("run fixture with inherited environment");
        assert!(
            result.status.success(),
            "{log:?} {fex:?}: {}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

/// A separate test process owns the hostile environment, so parallel tests cannot race it.
///
/// The script lists two tests, named after the `RUST_LOG` and the FEX L1
/// table option it sees.
#[test]
#[ignore = "spawned with an inherited environment by the parent regression test"]
fn benchmark_environment_fixture() {
    let common = Command::new("git")
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("resolve primary checkout");
    assert!(common.status.success());
    let common = PathBuf::from(String::from_utf8(common.stdout).unwrap().trim());
    let dir = common
        .parent()
        .expect("git directory parent")
        .join(".codex/evidence/benchmark-log-environment/tests")
        .join(std::process::id().to_string());
    fs::create_dir_all(&dir).unwrap();
    let script = dir.join("logging.sh");
    let (fex_key, fex_value) = FEX_FIXED_L1_TABLE;
    fs::write(
        &script,
        format!("printf '%s: test\\n' \"${{RUST_LOG-unset}}\" \"fex=${{{fex_key}-unset}}\"\n"),
    )
    .unwrap();
    let inherited = |key| std::env::var(key).unwrap_or_else(|_| "unset".to_owned());
    let expected_inherited = [inherited("RUST_LOG"), format!("fex={}", inherited(fex_key))];
    let timeout = Duration::from_secs(5);
    let mut ordinary = BinaryLauncher::new(
        Loader::Wine(PathBuf::from("/bin/sh")),
        &script,
        Some(&dir),
        timeout,
        Box::new(|_| {}),
    )
    .unwrap();
    assert_eq!(ordinary.list().unwrap(), expected_inherited);
    for name in ["base", "cand"] {
        let mut leg = spec(name);
        leg.wine = PathBuf::from("/bin/sh");
        leg.prefix = dir.join(name);
        for filter in ["info", SHAPE_RUST_LOG] {
            let mut launcher = leg_launcher(&leg, &script, Some(&dir), timeout, filter).unwrap();
            assert_eq!(
                launcher.list().unwrap(),
                [filter.to_owned(), format!("fex={fex_value}")]
            );
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_leg_with_a_layer_directory_gives_it_to_its_processes_as_winedllpath() {
    let dir = TestDir::new("bench-ab-dllpath");
    let script = dir.join("dllpath.sh");
    fs::write(&script, "printf '%s: test\\n' \"${WINEDLLPATH-unset}\"\n").unwrap();
    let inherited = std::env::var("WINEDLLPATH").unwrap_or_else(|_| "unset".to_owned());
    let timeout = Duration::from_secs(5);
    let mut leg = spec("v1");
    leg.wine = PathBuf::from("/bin/sh");
    leg.prefix = dir.join("prefix");
    let mut launcher = leg_launcher(&leg, &script, Some(&dir), timeout, "info").unwrap();
    assert_eq!(launcher.list().unwrap(), [inherited]);
    leg.dlls = Some(PathBuf::from("/tree/layers/base"));
    let mut launcher = leg_launcher(&leg, &script, Some(&dir), timeout, "info").unwrap();
    assert_eq!(launcher.list().unwrap(), ["/tree/layers/base"]);
}

#[test]
fn valid_perf_logs_and_external_timing_fallback_remain_accepted() {
    let path = Path::new("/ab/cand/0/e2e-42.log");
    for text in [
        "",
        "perf: no mtld3d::perf window\n",
        "[INFO] perf-kv: frame_us=12\n",
    ] {
        assert!(check_measurement_log(path, text).is_ok());
    }
}

#[test]
fn invalid_calibration_rejects_metrics_even_when_reported_at_shutdown() {
    let path = Path::new("/ab/cand/0/e2e-42.log");
    for marker in [
        "perf-invalid: calibration failed; rendering continues",
        "perf-invalid: final reason=calibration incomplete, retained_samples=1, rejected_samples=0",
    ] {
        let text = format!("[INFO] perf-kv: frame_us=12\n[ERROR] {marker}\n");
        let reason = check_measurement_log(path, &text).unwrap_err();
        assert!(reason.contains("e2e-42.log:2:"), "{reason}");
        assert!(reason.contains(marker), "{reason}");
    }
}

#[test]
fn round_scan_checks_child_and_retained_failed_process_logs() {
    let dir = TestDir::new("bench-invalid");
    let metrics = dir.join("bench-b.metrics");
    fs::write(&metrics, "metric b frame.p50 1 ms lower time\n").unwrap();
    for name in [
        "e2e-42.log",
        "bench-cold_start-child.log",
        "e2e-43.layer-log",
    ] {
        let log = dir.join(name);
        fs::write(
            &log,
            "[ERROR] perf-invalid: final reason=calibration incomplete\n",
        )
        .unwrap();
        let reason = check_measurement_logs(&dir).unwrap_err();
        assert!(reason.contains(name), "{reason}");
        fs::remove_file(log).unwrap();
    }
    assert!(check_measurement_logs(&dir).is_ok());
}
