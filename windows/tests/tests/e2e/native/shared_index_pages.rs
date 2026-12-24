//! Small dynamic index buffers in the host's `Lock` memory, where they share pages.
//!
//! A source is named before the first `Direct3DCreate9`, so each test runs in a child process.

use mtld3d_tests::{Harness, IndexBuffer, os};
use mtld3d_types::{
    D3D_OK, D3DFMT_INDEX16, D3DLOCK_DISCARD, D3DPOOL_DEFAULT, D3DUSAGE_DYNAMIC, D3DUSAGE_WRITEONLY,
};

use super::in_plain_child;
use crate::shared_index_pages::{
    check_a_draw_past_the_end, check_a_draw_past_the_end_under_locks,
    check_a_rename_beside_buffers_being_read, check_a_write_past_the_end,
    check_a_write_past_the_end_ends_the_sharing, check_buffers_held_past_their_device,
    check_every_buffer_draws_its_own_indices, check_memory_a_queued_draw_reads_is_not_handed_on,
};

/// The window a test reserves, far more than its creates need.
const WINDOW: usize = 4 << 30;

/// Run `workload` in the child `child` with a source for `Lock` memory named.
fn with_a_source(child: &str, workload: impl FnOnce(&os::LockWindow)) {
    in_plain_child(child, || {
        let (window, hr) = os::LockWindow::install(WINDOW);
        assert_eq!(hr, D3D_OK, "mtld3d_set_lock_memory_source");
        workload(window);
    });
}

/// 12,000 dynamic index buffers of a city builder's rain share the pages the source gives.
///
/// They hold 7 MB. At 16 KiB each they would take 188 MiB. Ten showers in a row take what one
/// does: the pages an earlier one gave back serve the next.
#[test]
fn small_dynamic_index_buffers_share_the_sources_pages() {
    /// The most they may take: slots of at most four times a buffer's bytes, and 16 MiB refills.
    const MOST: usize = 64 << 20;
    with_a_source("native-shared-index-pages", |window| {
        let h = Harness::new();
        let bytes = [0u8; 1_920];
        let before = window.reserved_bytes();
        for shower in 1..=10 {
            let buffers: Vec<IndexBuffer<'_>> = (0..12_000)
                .map(|index: usize| {
                    let len = [180, 420, 780, 1_020][index % 4];
                    let buffer = h.create_index_buffer(
                        len,
                        D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
                        D3DFMT_INDEX16,
                        D3DPOOL_DEFAULT,
                    );
                    buffer
                        .lock(0, 0, D3DLOCK_DISCARD)
                        .write(&bytes[..len as usize]);
                    buffer
                })
                .collect();
            assert_eq!(h.present(), D3D_OK, "Present");
            drop(buffers);
            for _ in 0..4 {
                h.render_once(0, |_| {});
                let _ = h.read_pixel(0, 0);
            }
            let taken = window.reserved_bytes() - before;
            assert!(
                taken <= MOST,
                "{} MiB of the source taken after {shower} showers",
                taken >> 20
            );
        }
    });
}

#[test]
fn every_index_buffer_of_a_page_draws_its_own_indices() {
    with_a_source("native-shared-index-own", |_| {
        check_every_buffer_draws_its_own_indices(&Harness::new());
    });
}

#[test]
fn a_slot_a_queued_draw_reads_is_not_handed_on() {
    with_a_source("native-shared-index-queued", |_| {
        check_memory_a_queued_draw_reads_is_not_handed_on(&Harness::new());
    });
}

#[test]
fn a_rename_leaves_the_other_buffers_of_the_page() {
    with_a_source("native-shared-index-rename", |_| {
        check_a_rename_beside_buffers_being_read(&Harness::new());
    });
}

#[test]
fn a_draw_past_the_end_reads_no_other_buffer_of_the_page() {
    with_a_source("native-shared-index-past", |_| {
        check_a_draw_past_the_end(&Harness::new());
    });
}

#[test]
fn a_draw_past_the_end_of_a_locked_buffer_loses_no_write() {
    with_a_source("native-shared-index-locked", |_| {
        check_a_draw_past_the_end_under_locks(&Harness::new());
    });
}

#[test]
fn buffers_held_past_their_device_keep_their_page() {
    with_a_source("native-shared-index-held", |_| {
        check_buffers_held_past_their_device();
    });
}

#[test]
fn a_write_past_the_end_is_reported_and_leaves_the_page() {
    with_a_source("native-shared-index-overrun", |_| {
        check_a_write_past_the_end(&Harness::new());
    });
}

#[test]
fn a_write_past_the_end_ends_the_sharing() {
    with_a_source("native-shared-index-ended", |_| {
        check_a_write_past_the_end_ends_the_sharing(&Harness::new());
    });
}
