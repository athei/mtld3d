//! Dynamic index buffers in the pages they share under Wine.

use mtld3d_tests::Harness;

use crate::{
    device::{run_in_private_log_child, running_as},
    shared_index_pages::{
        check_a_draw_past_the_end, check_a_draw_past_the_end_under_locks,
        check_a_rename_beside_buffers_being_read, check_a_write_past_the_end,
        check_a_write_past_the_end_ends_the_sharing, check_buffers_held_past_their_device,
        check_every_buffer_draws_its_own_indices,
        check_memory_a_queued_draw_reads_is_not_handed_on,
    },
};

#[test]
fn every_dynamic_index_buffer_draws_its_own_indices() {
    check_every_buffer_draws_its_own_indices(&Harness::new());
}

#[test]
fn memory_a_queued_draw_reads_its_indices_from_is_not_handed_on() {
    check_memory_a_queued_draw_reads_is_not_handed_on(&Harness::new());
}

#[test]
fn a_renamed_index_buffer_leaves_the_others_and_the_queued_draws() {
    check_a_rename_beside_buffers_being_read(&Harness::new());
}

#[test]
fn a_draw_past_the_end_of_an_index_buffer_reads_no_other_buffer() {
    check_a_draw_past_the_end(&Harness::new());
}

#[test]
fn a_draw_past_the_end_of_a_locked_index_buffer_loses_no_write() {
    check_a_draw_past_the_end_under_locks(&Harness::new());
}

#[test]
fn index_buffers_held_past_their_device_keep_their_memory() {
    check_buffers_held_past_their_device();
}

#[test]
fn a_write_past_the_end_of_an_index_buffer_ends_the_sharing() {
    check_a_write_past_the_end_ends_the_sharing(&Harness::new());
}

/// In a process of its own, whose log the check reads.
#[test]
fn a_write_past_the_end_of_an_index_buffer_is_reported() {
    const CHILD: &str = "index-buffer-overrun.exe";
    if running_as(CHILD) {
        check_a_write_past_the_end(&Harness::new());
    } else {
        run_in_private_log_child(CHILD, "warn");
    }
}
