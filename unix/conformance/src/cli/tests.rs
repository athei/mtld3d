//! Unit tests for the conformance runner's argument parser.
//!
//! One invocation runs one test binary, so `--wine`, `--exe` and `--arch` are
//! mandatory and each missing one must name itself in the error. The rest pin
//! the guard rails: unknown and retired flags fail loudly instead of being
//! ignored, `--repeat` refuses zero, and a filtered `--update-baseline` is
//! rejected before it can drop unselected subtests from the baseline, as is one
//! under a shader language of the caller's choice.

use super::parse_args;
use crate::model::{Arch, ShaderLanguage, Subtest, Variant};

fn args(tokens: &[&str]) -> std::vec::IntoIter<String> {
    tokens
        .iter()
        .map(|t| (*t).to_owned())
        .collect::<Vec<_>>()
        .into_iter()
}

/// The mandatory trio, for tests exercising some other flag.
fn base(extra: &[&str]) -> std::vec::IntoIter<String> {
    let mut tokens = vec!["--wine", "/w", "--exe", "/e", "--arch", "i686"];
    tokens.extend_from_slice(extra);
    args(&tokens)
}

#[test]
fn parses_flags_and_update() {
    let config = parse_args(base(&["--update-baseline", "--assets", "/a"])).unwrap();
    assert!(config.update);
    assert_eq!(config.wine.to_str(), Some("/w"));
    assert_eq!(config.exe.to_str(), Some("/e"));
    assert_eq!(config.arch, Arch::I686);
    assert_eq!(
        config.assets.as_deref().and_then(std::path::Path::to_str),
        Some("/a")
    );
}

#[test]
fn the_tests_wine_version_is_optional() {
    assert_eq!(parse_args(base(&[])).unwrap().tests_wine_version, None);
    let config = parse_args(base(&["--tests-wine-version", "wine-11.19"])).unwrap();
    assert_eq!(config.tests_wine_version.as_deref(), Some("wine-11.19"));
    let err = parse_args(base(&["--tests-wine-version"])).unwrap_err();
    assert!(
        err.contains("--tests-wine-version needs a version"),
        "{err}"
    );
}

#[test]
fn the_tests_release_is_optional() {
    assert_eq!(parse_args(base(&[])).unwrap().tests_release, None);
    let config = parse_args(base(&["--tests-release", "v0.4.0"])).unwrap();
    assert_eq!(config.tests_release.as_deref(), Some("v0.4.0"));
    let err = parse_args(base(&["--tests-release"])).unwrap_err();
    assert!(err.contains("--tests-release needs a release tag"), "{err}");
}

/// Only a run that diffs against the baseline holds the tests' version to it.
#[test]
fn a_re_record_and_a_repeat_run_are_no_gating_runs() {
    assert!(parse_args(base(&[])).unwrap().is_gating_run());
    assert!(
        parse_args(base(&["--only", "visual"]))
            .unwrap()
            .is_gating_run()
    );
    assert!(
        !parse_args(base(&["--update-baseline"]))
            .unwrap()
            .is_gating_run()
    );
    assert!(
        !parse_args(base(&["--only", "visual", "--repeat", "20"]))
            .unwrap()
            .is_gating_run()
    );
}

#[test]
fn variant_defaults_to_native_and_parses_scale() {
    let config = parse_args(base(&[])).unwrap();
    assert_eq!(config.variant, Variant::Native);
    let config = parse_args(base(&["--variant", "scale"])).unwrap();
    assert_eq!(config.variant, Variant::Scale);
    let err = parse_args(base(&["--variant", "intel"])).unwrap_err();
    assert!(err.contains("unknown variant"), "{err}");
}

#[test]
fn the_shader_language_is_optional_and_one_of_two() {
    assert_eq!(parse_args(base(&[])).unwrap().shader_language, None);
    for (value, language) in [("msl", ShaderLanguage::Msl), ("air", ShaderLanguage::Air)] {
        let config = parse_args(base(&["--shader-language", value])).unwrap();
        assert_eq!(config.shader_language, Some(language));
        assert!(config.is_gating_run(), "{value} is held to the baseline");
        assert_eq!(config.variant, Variant::Native);
    }
    let err = parse_args(base(&["--shader-language", "hlsl"])).unwrap_err();
    assert!(err.contains("unknown shader language"), "{err}");
    let err = parse_args(base(&["--shader-language"])).unwrap_err();
    assert!(err.contains("--shader-language needs msl|air"), "{err}");
}

#[test]
fn log_defaults_to_off_and_takes_a_filter() {
    let config = parse_args(base(&[])).unwrap();
    assert_eq!(config.log, "off");
    let config = parse_args(base(&["--log", "mtld3d=debug"])).unwrap();
    assert_eq!(config.log, "mtld3d=debug");
    let err = parse_args(base(&["--log"])).unwrap_err();
    assert!(err.contains("--log"), "{err}");
}

#[test]
fn assets_is_none_when_absent() {
    let config = parse_args(base(&[])).unwrap();
    assert!(config.assets.is_none());
}

#[test]
fn each_mandatory_flag_is_required() {
    let err = parse_args(args(&["--exe", "/e", "--arch", "x86_64"])).unwrap_err();
    assert!(err.contains("--wine"), "{err}");
    let err = parse_args(args(&["--wine", "/w", "--arch", "x86_64"])).unwrap_err();
    assert!(err.contains("--exe"), "{err}");
    let err = parse_args(args(&["--wine", "/w", "--exe", "/e"])).unwrap_err();
    assert!(err.contains("--arch"), "{err}");
}

/// The retired flag must fail loudly, not be silently ignored.
#[test]
fn wine_build_is_no_longer_a_flag() {
    let err = parse_args(base(&["--wine-build", "/wb"])).unwrap_err();
    assert!(err.contains("unknown argument"), "{err}");
}

#[test]
fn unknown_flag_errors() {
    let err = parse_args(base(&["--nope"])).unwrap_err();
    assert!(err.contains("unknown argument"), "{err}");
}

#[test]
fn only_defaults_to_unset_and_repeat_one() {
    let config = parse_args(base(&[])).unwrap();
    assert!(config.only.is_none());
    assert_eq!(config.repeat, 1);
}

#[test]
fn parses_only_and_repeat() {
    let config = parse_args(base(&["--only", "device", "--repeat", "20"])).unwrap();
    assert_eq!(config.only, Some(Subtest::Device));
    assert_eq!(config.repeat, 20);
}

#[test]
fn bad_subtest_and_arch_error() {
    let err = parse_args(base(&["--only", "nope"])).unwrap_err();
    assert!(err.contains("unknown subtest"), "{err}");
    for unknown in ["arm", "i686-arm64", "arm64x"] {
        let err =
            parse_args(args(&["--wine", "/w", "--exe", "/e", "--arch", unknown])).unwrap_err();
        assert!(err.contains("unknown arch"), "{err}");
    }
}

#[test]
fn repeat_zero_errors() {
    let err = parse_args(base(&["--repeat", "0"])).unwrap_err();
    assert!(err.contains(">= 1"), "{err}");
}

/// The language of the default is refused too: it could stop being the default.
#[test]
fn update_baseline_rejects_a_shader_language() {
    for value in ["msl", "air"] {
        let tokens = ["--update-baseline", "--shader-language", value];
        let err = parse_args(base(&tokens)).unwrap_err();
        assert!(
            err.contains("cannot be combined with --shader-language"),
            "{err}"
        );
    }
}

#[test]
fn update_baseline_rejects_filters() {
    let err = parse_args(base(&["--update-baseline", "--only", "device"])).unwrap_err();
    assert!(err.contains("cannot be combined"), "{err}");
}
