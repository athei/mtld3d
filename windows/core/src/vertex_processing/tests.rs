use mtld3d_types::{D3DCREATE_FPU_PRESERVE, D3DCREATE_MULTITHREADED};

use super::*;

#[test]
fn each_mode_flag_names_its_mode() {
    assert_eq!(
        vertex_processing_name(D3DCREATE_SOFTWARE_VERTEXPROCESSING),
        "software"
    );
    assert_eq!(
        vertex_processing_name(D3DCREATE_HARDWARE_VERTEXPROCESSING),
        "hardware"
    );
    assert_eq!(
        vertex_processing_name(D3DCREATE_MIXED_VERTEXPROCESSING),
        "mixed"
    );
}

#[test]
fn other_behaviour_flags_do_not_change_the_mode() {
    assert_eq!(
        vertex_processing_name(
            D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED | D3DCREATE_FPU_PRESERVE
        ),
        "hardware"
    );
    assert_eq!(
        vertex_processing_name(D3DCREATE_MULTITHREADED | D3DCREATE_FPU_PRESERVE),
        "none"
    );
    assert_eq!(vertex_processing_name(0), "none");
}

#[test]
fn software_and_mixed_devices_get_the_software_constant_file() {
    assert_eq!(
        vertex_float_rows(D3DCREATE_HARDWARE_VERTEXPROCESSING),
        MAX_VERTEX_SHADER_CONST
    );
    assert_eq!(
        vertex_float_rows(D3DCREATE_SOFTWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED),
        MAX_SOFTWARE_VERTEX_SHADER_CONST
    );
    assert_eq!(
        vertex_float_rows(D3DCREATE_MIXED_VERTEXPROCESSING),
        MAX_SOFTWARE_VERTEX_SHADER_CONST
    );
    assert_eq!(vertex_float_rows(0), MAX_VERTEX_SHADER_CONST);
}

#[test]
fn only_a_software_device_starts_in_software() {
    assert!(starts_in_software(D3DCREATE_SOFTWARE_VERTEXPROCESSING));
    assert!(!starts_in_software(D3DCREATE_MIXED_VERTEXPROCESSING));
    assert!(!starts_in_software(D3DCREATE_HARDWARE_VERTEXPROCESSING));
}

#[test]
fn only_a_mixed_device_switches_both_ways() {
    let cases = [
        (D3DCREATE_HARDWARE_VERTEXPROCESSING, false, true),
        (D3DCREATE_HARDWARE_VERTEXPROCESSING, true, false),
        (D3DCREATE_SOFTWARE_VERTEXPROCESSING, true, true),
        (D3DCREATE_SOFTWARE_VERTEXPROCESSING, false, false),
        (D3DCREATE_MIXED_VERTEXPROCESSING, true, true),
        (D3DCREATE_MIXED_VERTEXPROCESSING, false, true),
    ];
    for (flags, software, accepted) in cases {
        assert_eq!(
            accepts_software_mode(flags, software),
            accepted,
            "flags {flags:#x}, software {software}"
        );
    }
}

#[test]
fn the_reported_constant_count_follows_the_selected_mode() {
    assert_eq!(max_vertex_shader_const(false), 256);
    assert_eq!(max_vertex_shader_const(true), 8192);
}

#[test]
fn several_mode_flags_conflict() {
    assert_eq!(
        vertex_processing_name(
            D3DCREATE_SOFTWARE_VERTEXPROCESSING | D3DCREATE_HARDWARE_VERTEXPROCESSING
        ),
        "conflicting"
    );
    assert_eq!(
        vertex_processing_name(
            D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MIXED_VERTEXPROCESSING
        ),
        "conflicting"
    );
}
