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
