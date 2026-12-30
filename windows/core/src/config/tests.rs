//! Unit tests for the `mtld3d.conf` parser.
//!
//! `parse` is driven with file text, per-option variables and env-override text and the result
//! checked field by field: documented defaults, both values of every boolean, later assignments,
//! variables and env segments winning in that order, and malformed or unknown entries keeping
//! the previous value instead of derailing the rest of the input. Per-value shapes (MiB caps,
//! decimal render scale and its bounds, hex id lists, quoted strings) get their own cases.
//!
//! Every case here passes no app profile; the profile layer and its precedence against the
//! others live in `app_profile/tests.rs`, where a profile can be built.

use mtld3d_shared::mtl::{ColorSpacePolicy, SoftwareCursorPolicy};

use super::{
    AdapterSpoof, CursorScale, KEYS, Mtld3dConfig, assign, parse as parse_layers, variable_name,
};
use crate::{app_profile::AppProfile, shader_emit::ShaderLanguage};

/// [`parse_layers`] without per-option variables, which most cases do not concern.
fn parse(profile: Option<&AppProfile>, file_src: &str, env: Option<&str>) -> Mtld3dConfig {
    parse_layers(profile, file_src, &[], env)
}

/// Name and value pairs in the shape [`parse_layers`] takes.
fn variables(entries: &[(&str, &str)]) -> Vec<(String, String)> {
    entries
        .iter()
        .map(|&(name, value)| (name.to_owned(), value.to_owned()))
        .collect()
}

#[test]
fn empty_input_returns_defaults() {
    assert_eq!(parse(None, "", None), Mtld3dConfig::default());
}

#[test]
fn defaults_match_documented_values() {
    let d = Mtld3dConfig::default();
    assert!(!d.caps_all);
    assert!(!d.main_thread_checker);
    assert!(!d.fail_next_submit);
    assert!(d.hdr_enable);
    assert_eq!(d.color_space, ColorSpacePolicy::Passthrough);
    assert_eq!(d.cursor_scale, CursorScale::Auto);
    assert_eq!(d.cursor_software, SoftwareCursorPolicy::Off);
    assert!(d.shader_cache_enable);
    assert_eq!(d.shader_cache_dir, "");
    assert!(d.shader_async_compile);
    assert_eq!(d.log_dir, "");
    assert_eq!(d.bytecode_dump_dir, "");
    assert_eq!(d.skip_shaders, [] as [u64; 0]);
    assert_eq!(d.present_gate_file, "");
    assert!(!d.present_occluded);
    assert!(!d.query_flush_immediate);
    assert!(!d.query_event_immediate);
    assert!(!d.buffer_ignore_lock_bounds);
    assert!(!d.buffer_draw_time_upload);
    assert_eq!(d.vbib_retention_cap_bytes, 512 * 1024 * 1024);
    assert_eq!(d.pagebox_pool_cap_bytes, 128 * 1024 * 1024);
    assert_eq!(d.present_max_fps, 0);
    assert_eq!(d.present_clock_micro_hz, 0, "no clock");
    assert_eq!(d.present_max_frame_latency, 0, "auto");
    assert_eq!(d.render_scale_percent, 100);
}

/// The advertised video-memory ceiling defaults by guest width.
///
/// A 32-bit guest runs out of process address space long before a
/// unified-memory Mac runs out of GPU memory, and an engine that sizes its
/// streaming pool from the advertised figure will commit until it does.
#[test]
fn vram_budget_defaults_to_a_ceiling_only_on_a_32_bit_guest() {
    let d = parse(None, "", None);
    if cfg!(target_pointer_width = "32") {
        assert_eq!(d.vram_budget_cap_bytes, 1024 * 1024 * 1024);
    } else {
        assert_eq!(
            d.vram_budget_cap_bytes, 0,
            "a 64-bit guest keeps no ceiling"
        );
    }
}

#[test]
fn vram_budget_parses_as_mib_and_zero_lifts_the_ceiling() {
    assert_eq!(
        parse(None, "memory.vramBudgetMB = 512\n", None).vram_budget_cap_bytes,
        512 * 1024 * 1024
    );
    assert_eq!(
        parse(None, "memory.vramBudgetMB = 0\n", None).vram_budget_cap_bytes,
        0
    );
}

#[test]
fn pagebox_pool_cap_parses_as_mib() {
    let cfg = parse(None, "memory.pageboxPoolCapMB = 96\n", None);
    assert_eq!(cfg.pagebox_pool_cap_bytes, 96 * 1024 * 1024);
}

#[test]
fn pagebox_pool_cap_zero_disables() {
    let cfg = parse(
        None,
        "memory.pageboxPoolCapMB = 96\nmemory.pageboxPoolCapMB = 0\n",
        None,
    );
    assert_eq!(cfg.pagebox_pool_cap_bytes, 0);
}

#[test]
fn pagebox_pool_cap_garbage_keeps_default() {
    let cfg = parse(None, "memory.pageboxPoolCapMB = lots\n", None);
    assert_eq!(cfg.pagebox_pool_cap_bytes, 128 * 1024 * 1024);
}

#[test]
fn present_max_fps_positive_integer_parses() {
    let cfg = parse(None, "present.maxFps = 60\n", None);
    assert_eq!(cfg.present_max_fps, 60);
}

#[test]
fn present_max_fps_zero_means_uncapped() {
    let cfg = parse(None, "present.maxFps = 60\npresent.maxFps = 0\n", None);
    assert_eq!(cfg.present_max_fps, 0);
}

#[test]
fn present_max_fps_garbage_keeps_default() {
    let cfg = parse(None, "present.maxFps = fast\n", None);
    assert_eq!(cfg.present_max_fps, 0);
}

/// `present.clock` reads a decimal rate into micro-hertz, without a float on the way.
#[test]
fn present_clock_decimal_rate_becomes_micro_hertz() {
    let clock = |src: &str| parse(None, src, None).present_clock_micro_hz;
    assert_eq!(clock("present.clock = 50\n"), 50_000_000);
    assert_eq!(clock("present.clock = 59.94\n"), 59_940_000);
    assert_eq!(clock("present.clock = 59.940060\n"), 59_940_060);
    assert_eq!(clock("present.clock = 119.98218\n"), 119_982_180);
    assert_eq!(clock("present.clock = .5e0\n"), 0, "not a decimal");
    assert_eq!(
        clock("present.clock = 60.0000009\n"),
        60_000_000,
        "places past the sixth are cut"
    );
}

#[test]
fn present_clock_accepts_its_bounds_and_zero_turns_it_off() {
    let clock = |src: &str| parse(None, src, None).present_clock_micro_hz;
    assert_eq!(clock("present.clock = 1\n"), 1_000_000);
    assert_eq!(clock("present.clock = 1000\n"), 1_000_000_000);
    assert_eq!(clock("present.clock = 50\npresent.clock = 0\n"), 0);
}

#[test]
fn present_clock_out_of_range_or_garbage_keeps_the_value() {
    for src in [
        "present.clock = 50\npresent.clock = 0.5\n",
        "present.clock = 50\npresent.clock = 1000.000001\n",
        "present.clock = 50\npresent.clock = 5000000\n",
        "present.clock = 50\npresent.clock = -60\n",
        "present.clock = 50\npresent.clock = 60Hz\n",
        "present.clock = 50\npresent.clock = .\n",
        "present.clock = 50\npresent.clock = \n",
    ] {
        assert_eq!(
            parse(None, src, None).present_clock_micro_hz,
            50_000_000,
            "{src:?}"
        );
    }
}

#[test]
fn display_max_resolutions_defaults_to_every_size_and_takes_a_count() {
    assert_eq!(parse(None, "", None).max_resolutions, 0);
    let cfg = parse(None, "display.maxResolutions = 32\n", None);
    assert_eq!(cfg.max_resolutions, 32);
    let cleared = parse(
        None,
        "display.maxResolutions = 32\n",
        Some("display.maxResolutions=0"),
    );
    assert_eq!(cleared.max_resolutions, 0);
    let garbage = parse(
        None,
        "display.maxResolutions = 32\ndisplay.maxResolutions = all\n",
        None,
    );
    assert_eq!(garbage.max_resolutions, 32);
}

#[test]
fn present_max_frame_latency_takes_a_frame_count() {
    assert_eq!(
        parse(None, "present.maxFrameLatency = 1\n", None).present_max_frame_latency,
        1
    );
    assert_eq!(
        parse(None, "present.maxFrameLatency = 30\n", None).present_max_frame_latency,
        30
    );
}

#[test]
fn present_max_frame_latency_auto_follows_the_game() {
    let cfg = parse(
        None,
        "present.maxFrameLatency = 2\npresent.maxFrameLatency = AUTO\n",
        None,
    );
    assert_eq!(cfg.present_max_frame_latency, 0);
}

#[test]
fn present_max_frame_latency_out_of_range_or_garbage_keeps_the_value() {
    for invalid in ["0", "31", "-1", "low"] {
        let body = format!("present.maxFrameLatency = 4\npresent.maxFrameLatency = {invalid}\n");
        assert_eq!(
            parse(None, &body, None).present_max_frame_latency,
            4,
            "{invalid} is refused"
        );
    }
}

#[test]
fn render_scale_float_becomes_a_percentage() {
    assert_eq!(
        parse(None, "render.scale = 0.5\n", None).render_scale_percent,
        50
    );
    assert_eq!(
        parse(None, "render.scale = 0.75\n", None).render_scale_percent,
        75
    );
    assert_eq!(
        parse(None, "render.scale = 1\n", None).render_scale_percent,
        100
    );
}

#[test]
fn render_scale_accepts_its_exact_bounds() {
    assert_eq!(
        parse(None, "render.scale = 0.01\n", None).render_scale_percent,
        1
    );
    assert_eq!(
        parse(None, "render.scale = 1.0\n", None).render_scale_percent,
        100
    );
}

#[test]
fn render_scale_out_of_range_keeps_default() {
    for src in [
        // Above 1.0 has no path home: the present-side scaler only
        // enlarges, so a render bigger than the drawable cannot resolve.
        "render.scale = 1.5\n",
        "render.scale = 2.5\n",
        "render.scale = 0\n",
        "render.scale = -1\n",
        // Far outside u32: must be rejected, not saturated into range.
        "render.scale = 1e20\n",
        "render.scale = inf\n",
        "render.scale = NaN\n",
        "render.scale = half\n",
    ] {
        assert_eq!(
            parse(None, src, None).render_scale_percent,
            100,
            "{src:?} must keep the default"
        );
    }
}

#[test]
fn query_flush_immediate_round_trips_false() {
    let cfg = parse(None, "query.flushImmediate = false\n", None);
    assert!(!cfg.query_flush_immediate);
}

#[test]
fn query_flush_immediate_round_trips_true() {
    let cfg = parse(None, "query.flushImmediate = true\n", None);
    assert!(cfg.query_flush_immediate);
}

#[test]
fn query_event_immediate_round_trips_false() {
    let cfg = parse(None, "query.eventImmediate = false\n", None);
    assert!(!cfg.query_event_immediate);
}

#[test]
fn query_event_immediate_round_trips_true() {
    let cfg = parse(None, "query.eventImmediate = true\n", None);
    assert!(cfg.query_event_immediate);
}

#[test]
fn depth_alias_same_size_defaults_off_and_round_trips() {
    let cfg = parse(None, "", None);
    assert!(!cfg.depth_alias_same_size);
    let cfg = parse(None, "depth.aliasSameSize = true\n", None);
    assert!(cfg.depth_alias_same_size);
}

#[test]
fn buffer_ignore_lock_bounds_defaults_off_and_round_trips() {
    let cfg = parse(None, "", None);
    assert!(!cfg.buffer_ignore_lock_bounds);
    let cfg = parse(None, "buffer.ignoreLockBounds = true\n", None);
    assert!(cfg.buffer_ignore_lock_bounds);
    let cfg = parse(None, "buffer.ignoreLockBounds = false\n", None);
    assert!(!cfg.buffer_ignore_lock_bounds);
}

#[test]
fn buffer_draw_time_upload_defaults_off_and_round_trips() {
    let cfg = parse(None, "", None);
    assert!(!cfg.buffer_draw_time_upload);
    let cfg = parse(None, "buffer.drawTimeUpload = true\n", None);
    assert!(cfg.buffer_draw_time_upload);
    assert!(
        !cfg.buffer_ignore_lock_bounds,
        "the two buffer keys are independent"
    );
    let cfg = parse(
        None,
        "buffer.drawTimeUpload = true\n",
        Some("buffer.drawTimeUpload=false"),
    );
    assert!(!cfg.buffer_draw_time_upload);
}

#[test]
fn cursor_scale_auto_keyword_case_insensitive() {
    let cfg = parse(None, "cursor.scale = Auto\n", None);
    assert_eq!(cfg.cursor_scale, CursorScale::Auto);
}

#[test]
fn cursor_scale_positive_integer_parses_to_fixed() {
    let cfg = parse(None, "cursor.scale = 3\n", None);
    assert_eq!(cfg.cursor_scale, CursorScale::Fixed(3));
}

#[test]
fn cursor_scale_zero_keeps_default() {
    let cfg = parse(None, "cursor.scale = 0\n", None);
    assert_eq!(cfg.cursor_scale, CursorScale::Auto);
}

#[test]
fn cursor_scale_garbage_keeps_default() {
    let cfg = parse(None, "cursor.scale = jumbo\n", None);
    assert_eq!(cfg.cursor_scale, CursorScale::Auto);
}

#[test]
fn cursor_scale_auto_follows_the_display() {
    // Resolved again on every display move, so both readings of the same
    // policy have to answer for the display they were handed.
    assert_eq!(CursorScale::Auto.resolve(1), 1);
    assert_eq!(CursorScale::Auto.resolve(2), 2);
}

#[test]
fn cursor_scale_override_ignores_the_display() {
    assert_eq!(CursorScale::Fixed(3).resolve(1), 3);
    assert_eq!(CursorScale::Fixed(3).resolve(2), 3);
}

#[test]
fn cursor_scale_resolves_into_the_hcursor_range() {
    assert_eq!(CursorScale::Auto.resolve(0), 1);
    assert_eq!(CursorScale::Auto.resolve(99), 8);
    assert_eq!(CursorScale::Fixed(0).resolve(2), 1);
    assert_eq!(CursorScale::Fixed(99).resolve(2), 8);
}

#[test]
fn cursor_software_accepts_all_three_values_case_insensitive() {
    let cfg = parse(None, "cursor.software = TRUE\n", None);
    assert_eq!(cfg.cursor_software, SoftwareCursorPolicy::On);

    let cfg = parse(None, "cursor.software = Auto\n", None);
    assert_eq!(cfg.cursor_software, SoftwareCursorPolicy::Auto);

    let cfg = parse(
        None,
        "cursor.software = true\ncursor.software = False\n",
        None,
    );
    assert_eq!(cfg.cursor_software, SoftwareCursorPolicy::Off);
}

#[test]
fn cursor_software_garbage_keeps_default() {
    let cfg = parse(None, "cursor.software = maybe\n", None);
    assert_eq!(cfg.cursor_software, SoftwareCursorPolicy::Off);
}

#[test]
fn cursor_software_auto_follows_the_hdr_path() {
    assert!(SoftwareCursorPolicy::Auto.resolve(true));
    assert!(!SoftwareCursorPolicy::Auto.resolve(false));
}

#[test]
fn cursor_software_overrides_ignore_the_hdr_path() {
    assert!(SoftwareCursorPolicy::On.resolve(false));
    assert!(SoftwareCursorPolicy::On.resolve(true));
    assert!(!SoftwareCursorPolicy::Off.resolve(false));
    assert!(!SoftwareCursorPolicy::Off.resolve(true));
}

#[test]
fn color_space_accepts_both_policies_case_insensitive() {
    let cfg = parse(None, "color.space = accurate\n", None);
    assert_eq!(cfg.color_space, ColorSpacePolicy::Accurate);

    let cfg = parse(None, "color.space = PASSTHROUGH\n", None);
    assert_eq!(cfg.color_space, ColorSpacePolicy::Passthrough);
}

#[test]
fn color_space_unknown_value_keeps_default() {
    let cfg = parse(None, "color.space = vivid\n", None);
    assert_eq!(cfg.color_space, ColorSpacePolicy::Passthrough);
}

#[test]
fn comments_and_blank_lines_are_skipped() {
    let src = "\
        # comment\n\
        \n\
        \t  \n\
        color.hdr.enable = true\n\
        # debug.capsAll = true\n\
    ";
    let cfg = parse(None, src, None);
    assert!(cfg.hdr_enable);
    assert!(!cfg.caps_all);
}

#[test]
fn main_thread_checker_defaults_off_and_parses_on() {
    assert!(!parse(None, "", None).main_thread_checker, "off by default");
    assert!(parse(None, "debug.mainThreadChecker = true\n", None).main_thread_checker);
    assert!(!parse(None, "debug.mainThreadChecker = false\n", None).main_thread_checker);
    assert!(
        !parse(None, "debug.mainThreadChecker = maybe\n", None).main_thread_checker,
        "an unparsable value keeps the default"
    );
    assert!(
        parse(None, "", Some("debug.mainThreadChecker=true")).main_thread_checker,
        "the env override reaches the key"
    );
}

#[test]
fn fail_next_submit_defaults_off_and_parses_on() {
    assert!(!parse(None, "", None).fail_next_submit, "off by default");
    assert!(parse(None, "debug.failNextSubmit = true\n", None).fail_next_submit);
    assert!(!parse(None, "debug.failNextSubmit = false\n", None).fail_next_submit);
    assert!(
        !parse(None, "debug.failNextSubmit = maybe\n", None).fail_next_submit,
        "an unparsable value keeps the default"
    );
    assert!(
        parse(None, "", Some("debug.failNextSubmit=true")).fail_next_submit,
        "the env override reaches the key"
    );
}

#[test]
fn render_lod_bias_defaults_on_and_parses_off() {
    assert!(parse(None, "", None).render_lod_bias, "on by default");
    assert!(!parse(None, "render.lodBias = false\n", None).render_lod_bias);
    assert!(parse(None, "render.lodBias = true\n", None).render_lod_bias);
    assert!(
        parse(None, "render.lodBias = maybe\n", None).render_lod_bias,
        "an unparsable value keeps the default"
    );
}

#[test]
fn render_panel_fit_defaults_on_and_parses_off() {
    assert!(parse(None, "", None).render_panel_fit, "on by default");
    assert!(!parse(None, "render.panelFit = false\n", None).render_panel_fit);
    assert!(parse(None, "render.panelFit = true\n", None).render_panel_fit);
    assert!(
        parse(None, "render.panelFit = maybe\n", None).render_panel_fit,
        "an unparsable value keeps the default"
    );
}

#[test]
fn shader_language_defaults_to_msl_and_parses_both() {
    let language = |text| parse(None, text, None).shader_language;
    assert_eq!(language(""), ShaderLanguage::Msl);
    assert_eq!(language("shader.language = air\n"), ShaderLanguage::Air);
    assert_eq!(language("shader.language = AIR\n"), ShaderLanguage::Air);
    assert_eq!(language("shader.language = msl\n"), ShaderLanguage::Msl);
    assert_eq!(
        language("shader.language = air\nshader.language = spirv\n"),
        ShaderLanguage::Air,
        "an unknown language keeps what was set"
    );
}

#[test]
fn boolean_keys_round_trip_both_values() {
    let cfg = parse(
        None,
        "debug.capsAll = true\ncolor.hdr.enable = false\nshaderCache.enable = false\n\
         debug.mainThreadChecker = true\nshader.asyncCompile = false\n",
        None,
    );
    assert!(cfg.caps_all);
    assert!(cfg.main_thread_checker);
    assert!(!cfg.hdr_enable);
    assert!(!cfg.shader_cache_enable);
    assert!(!cfg.shader_async_compile);
}

#[test]
fn booleans_are_case_insensitive() {
    let cfg = parse(
        None,
        "debug.capsAll = TRUE\ncolor.hdr.enable = False\n",
        None,
    );
    assert!(cfg.caps_all);
    assert!(!cfg.hdr_enable);
}

#[test]
fn whitespace_around_equals_is_tolerated() {
    let cfg = parse(
        None,
        "  debug.capsAll=true  \ncolor.hdr.enable\t=\ttrue\n",
        None,
    );
    assert!(cfg.caps_all);
    assert!(cfg.hdr_enable);
}

#[test]
fn quoted_string_value_preserves_inner_whitespace() {
    let cfg = parse(None, "debug.bytecodeDumpDir = \" /tmp/x \"\n", None);
    assert_eq!(cfg.bytecode_dump_dir, " /tmp/x ");
}

#[test]
fn unquoted_string_value_is_trimmed() {
    let cfg = parse(None, "debug.bytecodeDumpDir = /tmp/x\n", None);
    assert_eq!(cfg.bytecode_dump_dir, "/tmp/x");
}

#[test]
fn log_dir_is_a_plain_string() {
    let cfg = parse(None, "log.dir = logs\\mtld3d\n", None);
    assert_eq!(cfg.log_dir, "logs\\mtld3d");
    let cfg = parse(None, "", Some("log.dir=C:\\mtld3d-logs"));
    assert_eq!(cfg.log_dir, "C:\\mtld3d-logs");
}

#[test]
fn shader_cache_dir_is_a_plain_string() {
    let cfg = parse(None, "shaderCache.dir = cache\\mtld3d\n", None);
    assert_eq!(cfg.shader_cache_dir, "cache\\mtld3d");
    assert!(
        cfg.shader_cache_enable,
        "naming a directory leaves the switch"
    );
    let cfg = parse(None, "", Some("shaderCache.dir=/Users/a b/cache"));
    assert_eq!(cfg.shader_cache_dir, "/Users/a b/cache");
}

#[test]
fn present_gate_file_is_a_plain_string() {
    let cfg = parse(
        None,
        "debug.presentGateFile = C:\\users\\x\\Temp\\gate\n",
        None,
    );
    assert_eq!(cfg.present_gate_file, "C:\\users\\x\\Temp\\gate");
    let cfg = parse(None, "", Some("debug.presentGateFile=gate.txt"));
    assert_eq!(
        cfg.present_gate_file, "gate.txt",
        "the env override reaches the key"
    );
    let cfg = parse(None, "debug.presentGateFile =\n", None);
    assert!(cfg.present_gate_file.is_empty(), "empty disables the gate");
}

#[test]
fn present_occluded_defaults_off_and_parses_on() {
    assert!(!parse(None, "", None).present_occluded, "off by default");
    assert!(parse(None, "debug.presentOccluded = true\n", None).present_occluded);
    assert!(!parse(None, "debug.presentOccluded = false\n", None).present_occluded);
    assert!(
        !parse(None, "debug.presentOccluded = maybe\n", None).present_occluded,
        "an unparsable value keeps the default"
    );
    assert!(
        parse(None, "", Some("debug.presentOccluded=true")).present_occluded,
        "the env override reaches the key"
    );
}

#[test]
fn empty_string_disables_bytecode_dump() {
    let cfg = parse(None, "debug.bytecodeDumpDir =\n", None);
    assert_eq!(cfg.bytecode_dump_dir, "");
}

#[test]
fn hex_list_parses_with_and_without_0x_prefix() {
    let cfg = parse(None, "debug.skipShaders = 0xabc, def, 0x12345\n", None);
    assert_eq!(cfg.skip_shaders, vec![0xabc, 0xdef, 0x1_2345]);
}

#[test]
fn hex_list_drops_unparseable_entries_silently() {
    let cfg = parse(None, "debug.skipShaders = abc, gggg, def,, , 0\n", None);
    assert_eq!(cfg.skip_shaders, vec![0xabc, 0xdef, 0]);
}

#[test]
fn unknown_key_does_not_corrupt_other_assignments() {
    let cfg = parse(None, "bogusKey = whatever\ncolor.hdr.enable = true\n", None);
    assert!(cfg.hdr_enable);
}

#[test]
fn missing_equals_line_is_skipped() {
    let cfg = parse(
        None,
        "not a key value pair\ncolor.hdr.enable = true\n",
        None,
    );
    assert!(cfg.hdr_enable);
}

#[test]
fn non_boolean_value_keeps_default() {
    // Canary is a key that defaults to `false`, so a parser that
    // wrongly assigned `true` on garbage would fail here; with a
    // `true`-defaulting key the two outcomes are indistinguishable.
    let cfg = parse(None, "debug.capsAll = maybe\n", None);
    assert!(!cfg.caps_all, "default must be preserved");
}

#[test]
fn later_assignment_wins() {
    let cfg = parse(None, "debug.capsAll = false\ndebug.capsAll = true\n", None);
    assert!(cfg.caps_all);
}

#[test]
fn env_override_after_file_wins() {
    let cfg = parse(
        None,
        "color.hdr.enable = false\n",
        Some("color.hdr.enable=true"),
    );
    assert!(cfg.hdr_enable);
}

#[test]
fn env_override_merges_with_file() {
    let cfg = parse(None, "cursor.scale = 2\n", Some("color.hdr.enable=true"));
    assert_eq!(cfg.cursor_scale, CursorScale::Fixed(2));
    assert!(cfg.hdr_enable);
}

#[test]
fn env_override_supports_all_keys() {
    let env = "debug.capsAll=true\
        ;color.hdr.enable=true\
        ;color.space=accurate\
        ;cursor.scale=4\
        ;shaderCache.enable=false\
        ;debug.bytecodeDumpDir=/tmp/x\
        ;debug.skipShaders=0xabc,def\
        ;query.flushImmediate=false\
        ;query.eventImmediate=true\
        ;memory.vbibRetentionCapMB=256\
        ;memory.pageboxPoolCapMB=96\
        ;present.maxFps=72\
        ;render.scale=0.5";
    let cfg = parse(None, "", Some(env));
    assert!(cfg.caps_all);
    assert!(cfg.hdr_enable);
    assert_eq!(cfg.color_space, ColorSpacePolicy::Accurate);
    assert_eq!(cfg.cursor_scale, CursorScale::Fixed(4));
    assert!(!cfg.shader_cache_enable);
    assert_eq!(cfg.bytecode_dump_dir, "/tmp/x");
    assert_eq!(cfg.skip_shaders, vec![0xabc, 0xdef]);
    assert!(!cfg.query_flush_immediate);
    assert!(cfg.query_event_immediate);
    assert_eq!(cfg.vbib_retention_cap_bytes, 256 * 1024 * 1024);
    assert_eq!(cfg.pagebox_pool_cap_bytes, 96 * 1024 * 1024);
    assert_eq!(cfg.present_max_fps, 72);
    assert_eq!(cfg.render_scale_percent, 50);
}

#[test]
fn every_listed_key_is_decoded() {
    for key in KEYS {
        let mut cfg = Mtld3dConfig::default();
        assert!(assign(&mut cfg, "test", key, "1"), "{key} has no field");
    }
}

#[test]
fn every_key_has_a_variable_of_its_own() {
    let mut names: Vec<String> = KEYS.into_iter().map(variable_name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), KEYS.len(), "two keys share a variable");
    assert_eq!(
        variable_name("color.hdr.enable"),
        "MTLD3D_CONFIG_COLOR_HDR_ENABLE"
    );
}

/// The sample file and the key list name the same options.
#[test]
fn the_sample_file_documents_exactly_the_listed_keys() {
    let mut documented: Vec<&str> = include_str!("../../../../mtld3d.conf")
        .lines()
        .filter_map(|line| line.strip_prefix("# ")?.split_once(" = "))
        .map(|(key, _)| key)
        .filter(|key| key.contains('.') && !key.contains([' ', '`']))
        .collect();
    documented.sort_unstable();
    let mut listed = KEYS;
    listed.sort_unstable();
    assert_eq!(documented, listed);
}

#[test]
fn a_variable_sets_its_option() {
    let vars = variables(&[
        ("MTLD3D_CONFIG_COLOR_HDR_ENABLE", "false"),
        ("MTLD3D_CONFIG_COLOR_SPACE", "accurate"),
        ("MTLD3D_CONFIG_CURSOR_SOFTWARE", " true "),
        ("MTLD3D_CONFIG_LOG_DIR", "\"/tmp/a b\""),
        ("MTLD3D_CONFIG_PRESENT_MAXFPS", "60"),
        ("MTLD3D_CONFIG_RENDER_SCALE", "0.75"),
    ]);
    let cfg = parse_layers(None, "", &vars, None);
    assert!(!cfg.hdr_enable);
    assert_eq!(cfg.color_space, ColorSpacePolicy::Accurate);
    assert_eq!(cfg.cursor_software, SoftwareCursorPolicy::On);
    assert_eq!(cfg.log_dir, "/tmp/a b");
    assert_eq!(cfg.present_max_fps, 60);
    assert_eq!(cfg.render_scale_percent, 75);
}

#[test]
fn a_variable_beats_the_file_and_the_env_override_beats_both() {
    let file = "present.maxFps = 30\nrender.scale = 0.5\ncursor.scale = 2\n";
    let vars = variables(&[
        ("MTLD3D_CONFIG_PRESENT_MAXFPS", "60"),
        ("MTLD3D_CONFIG_RENDER_SCALE", "0.75"),
    ]);
    let cfg = parse_layers(None, file, &vars, Some("present.maxFps=90"));
    assert_eq!(cfg.present_max_fps, 90, "MTLD3D_CONFIG is the strongest");
    assert_eq!(cfg.render_scale_percent, 75, "the variable beats the file");
    assert_eq!(cfg.cursor_scale, CursorScale::Fixed(2), "the file is kept");
}

#[test]
fn an_unknown_blank_or_malformed_variable_keeps_the_layer_below() {
    let vars = variables(&[
        ("MTLD3D_CONFIG_", "true"),
        ("MTLD3D_CONFIG_BOGUS_KEY", "true"),
        ("MTLD3D_CONFIG_COLOR_HDR_ENABLE", "maybe"),
        ("MTLD3D_CONFIG_CURSOR_SCALE", "3"),
        ("MTLD3D_CONFIG_PRESENT_MAXFPS", "  "),
        ("MTLD3D_CONFIG_debug.capsAll", "true"),
    ]);
    let file = "color.hdr.enable = false\npresent.maxFps = 30\n";
    let expected = parse(None, &format!("{file}cursor.scale = 3\n"), None);
    assert_eq!(parse_layers(None, file, &vars, None), expected);
}

#[test]
fn env_override_empty_segments_skipped() {
    let cfg = parse(None, "", Some(";;color.hdr.enable=true;;"));
    assert!(cfg.hdr_enable);
}

#[test]
fn env_override_lists_keep_comma_separator() {
    let from_file = parse(None, "debug.skipShaders = 0xabc, 0xdef\n", None);
    let from_env = parse(None, "", Some("debug.skipShaders=0xabc,0xdef"));
    assert_eq!(from_file.skip_shaders, from_env.skip_shaders);
    assert_eq!(from_env.skip_shaders, vec![0xabc, 0xdef]);
}

#[test]
fn env_override_unknown_key_keeps_other_assignments() {
    let cfg = parse(None, "", Some("bogus.key=foo;color.hdr.enable=true"));
    assert!(cfg.hdr_enable);
}

#[test]
fn env_override_none_matches_file_only() {
    let src = "debug.capsAll = true\ncursor.scale = 3\n";
    assert_eq!(parse(None, src, None), parse(None, src, Some("")));
}

#[test]
fn adapter_spoof_parses_all_values() {
    assert_eq!(
        parse(None, "adapter.spoof = nvidia\n", None).adapter_spoof,
        AdapterSpoof::Nvidia
    );
    assert_eq!(
        parse(None, "adapter.spoof = AMD\n", None).adapter_spoof,
        AdapterSpoof::Amd
    );
    assert_eq!(
        parse(None, "adapter.spoof = ati\n", None).adapter_spoof,
        AdapterSpoof::Amd
    );
    assert_eq!(
        parse(None, "adapter.spoof = none\n", None).adapter_spoof,
        AdapterSpoof::None
    );
}

#[test]
fn adapter_spoof_rejects_unknown_vendor() {
    let cfg = parse(None, "adapter.spoof = matrox\n", None);
    assert_eq!(cfg.adapter_spoof, AdapterSpoof::None, "default preserved");
}

#[test]
fn df_formats_defaults_on_and_parses_off() {
    assert!(parse(None, "", None).df_formats);
    assert!(!parse(None, "caps.dfFormats = false\n", None).df_formats);
}
