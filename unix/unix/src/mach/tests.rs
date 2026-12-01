use super::*;

/// `BOOTSTRAP_UNKNOWN_SERVICE` of `<bootstrap.h>`.
const BOOTSTRAP_UNKNOWN_SERVICE: libc::kern_return_t = 1102;

#[test]
fn an_unknown_name_fails_in_the_look_up_with_unknown_service() {
    let error = look_up(c"mtld3d-test-no-such-service")
        .err()
        .expect("nothing is registered under the name");
    assert_eq!(error, LookUpError::LookUp(BOOTSTRAP_UNKNOWN_SERVICE));
    assert_eq!(error.to_string(), "bootstrap_look_up failed (0x44e)");
}

#[test]
fn each_failed_call_names_itself() {
    assert_eq!(
        LookUpError::BootstrapPort(libc::KERN_INVALID_ARGUMENT).to_string(),
        "task_get_special_port(TASK_BOOTSTRAP_PORT) failed (0x4)"
    );
}
