use super::*;

#[test]
fn a_fresh_mask_leaves_every_subresource_to_the_staging() {
    let mask = LevelAuthorityMask::new();
    for face in 0..FACE_COUNT {
        for level in 0..15 {
            assert!(!mask.gpu_holds(face, level), "face {face} level {level}");
        }
    }
}

#[test]
fn a_write_of_an_unclaimed_level_is_served_from_staging() {
    let mask = LevelAuthorityMask::new();
    assert_eq!(mask.plan_write(0, 0, false), WritePlan::WriteStaging);
    assert_eq!(mask.plan_write(0, 0, true), WritePlan::WriteStaging);
}

#[test]
fn a_partial_write_of_a_claimed_level_reads_it_back() {
    let mut mask = LevelAuthorityMask::new();
    mask.gpu_wrote(0, 2);
    assert_eq!(mask.plan_write(0, 2, false), WritePlan::ReadBackFirst);
}

#[test]
fn a_whole_level_write_of_a_claimed_level_skips_the_read_back() {
    let mut mask = LevelAuthorityMask::new();
    mask.gpu_wrote(0, 0);
    assert_eq!(mask.plan_write(0, 0, true), WritePlan::Overwrite);
}

/// The claim goes at the write that defines the level, so the next one is free.
///
/// A `D3DLOCK_DISCARD` map takes the whole-level branch: leaving the claim
/// standing would make the map after it read back pixels the application had
/// already overwritten.
#[test]
fn a_whole_level_write_releases_the_claim() {
    let mut mask = LevelAuthorityMask::new();
    mask.gpu_wrote(0, 0);
    assert_eq!(mask.plan_write(0, 0, true), WritePlan::Overwrite);
    mask.staging_wrote(0, 0);
    assert!(
        !mask.gpu_holds(0, 0),
        "the whole-level write released the claim"
    );
    assert_eq!(
        mask.plan_write(0, 0, false),
        WritePlan::WriteStaging,
        "the write after it pays no read back"
    );
}

#[test]
fn a_read_back_releases_the_claim() {
    let mut mask = LevelAuthorityMask::new();
    mask.gpu_wrote(0, 3);
    assert_eq!(mask.plan_write(0, 3, false), WritePlan::ReadBackFirst);
    mask.staging_wrote(0, 3);
    assert!(!mask.gpu_holds(0, 3));
    assert_eq!(mask.plan_write(0, 3, false), WritePlan::WriteStaging);
}

#[test]
fn levels_are_claimed_independently() {
    let mut mask = LevelAuthorityMask::new();
    mask.gpu_wrote(0, 1);
    mask.gpu_wrote(0, 4);
    assert_eq!(mask.plan_write(0, 1, true), WritePlan::Overwrite);
    assert!(
        mask.gpu_holds(0, 4),
        "one level's write leaves the others alone"
    );
    assert_eq!(mask.plan_write(0, 0, false), WritePlan::WriteStaging);
    assert_eq!(mask.plan_write(0, 4, false), WritePlan::ReadBackFirst);
}

/// A blit into one cube face says nothing about the same level of the others.
#[test]
fn faces_are_claimed_independently() {
    let mut mask = LevelAuthorityMask::new();
    mask.gpu_wrote(3, 0);
    assert!(mask.gpu_holds(3, 0));
    for face in [0, 1, 2, 4, 5] {
        assert!(!mask.gpu_holds(face, 0), "face {face}");
        assert_eq!(mask.plan_write(face, 0, false), WritePlan::WriteStaging);
    }
    assert_eq!(mask.plan_write(3, 0, false), WritePlan::ReadBackFirst);
}

/// Releasing one face's claim leaves the other faces' claims standing.
#[test]
fn a_write_of_one_face_leaves_the_others_claimed() {
    let mut mask = LevelAuthorityMask::new();
    for face in 0..FACE_COUNT {
        mask.gpu_wrote(face, 2);
    }
    assert_eq!(mask.plan_write(1, 2, true), WritePlan::Overwrite);
    mask.staging_wrote(1, 2);
    assert!(!mask.gpu_holds(1, 2));
    for face in [0, 2, 3, 4, 5] {
        assert!(mask.gpu_holds(face, 2), "face {face}");
    }
}

/// A level past the mask's width is never claimed, so it never reads back.
#[test]
fn a_level_past_the_mask_stays_with_the_staging() {
    let mut mask = LevelAuthorityMask::new();
    mask.gpu_wrote(0, u32::BITS as usize);
    assert!(!mask.gpu_holds(0, u32::BITS as usize));
    assert_eq!(
        mask.plan_write(0, u32::BITS as usize, false),
        WritePlan::WriteStaging
    );
}

/// A face past the six a cube carries is never claimed either.
#[test]
fn a_face_past_the_mask_stays_with_the_staging() {
    let mut mask = LevelAuthorityMask::new();
    mask.gpu_wrote(FACE_COUNT, 0);
    assert!(!mask.gpu_holds(FACE_COUNT, 0));
    assert_eq!(
        mask.plan_write(FACE_COUNT, 0, false),
        WritePlan::WriteStaging
    );
}

#[test]
fn failed_materialization_keeps_every_face_and_mip_for_retry() {
    for face in 0..FACE_COUNT {
        for level in 0..15 {
            let mut mask = LevelAuthorityMask::new();
            mask.gpu_wrote(face, level);
            assert_eq!(
                mask.plan_write(face, level, false),
                WritePlan::ReadBackFirst
            );
            // No staging write completed, so the next attempt still needs the GPU.
            assert!(mask.gpu_holds(face, level), "face {face} level {level}");
            assert_eq!(
                mask.plan_write(face, level, false),
                WritePlan::ReadBackFirst
            );
            assert!(
                mask.gpu_holds(face, level),
                "retry face {face} level {level}"
            );
        }
    }
}

#[test]
fn an_unfinished_whole_overwrite_keeps_the_gpu_copy() {
    for face in 0..FACE_COUNT {
        for level in 0..15 {
            let mut mask = LevelAuthorityMask::new();
            mask.gpu_wrote(face, level);
            assert_eq!(mask.plan_write(face, level, true), WritePlan::Overwrite);
            // A later copy bounds check can reject before the write completes.
            assert!(mask.gpu_holds(face, level), "face {face} level {level}");
            assert_eq!(
                mask.plan_write(face, level, false),
                WritePlan::ReadBackFirst
            );
        }
    }
}

#[test]
fn a_recreated_level_keeps_its_failed_readback_obligation() {
    let mut mask = LevelAuthorityMask::new();
    // Freshly allocated staging has no copy of the released level's GPU pixels.
    mask.gpu_wrote(0, 4);
    for _ in 0..3 {
        assert_eq!(mask.plan_write(0, 4, false), WritePlan::ReadBackFirst);
        assert!(mask.gpu_holds(0, 4));
    }
    assert_eq!(mask.plan_write(0, 4, true), WritePlan::Overwrite);
    assert!(mask.gpu_holds(0, 4));
}

#[test]
fn successful_retry_commits_only_its_face_and_mip() {
    for completed_face in 0..FACE_COUNT {
        for completed_level in 0..15 {
            let mut mask = LevelAuthorityMask::new();
            for face in 0..FACE_COUNT {
                for level in 0..15 {
                    mask.gpu_wrote(face, level);
                }
            }
            for readback_completed in [false, false, true] {
                assert_eq!(
                    mask.plan_write(completed_face, completed_level, false),
                    WritePlan::ReadBackFirst
                );
                if readback_completed {
                    mask.staging_wrote(completed_face, completed_level);
                }
                for face in 0..FACE_COUNT {
                    for level in 0..15 {
                        let committed = readback_completed
                            && face == completed_face
                            && level == completed_level;
                        assert_eq!(mask.gpu_holds(face, level), !committed);
                    }
                }
            }
            assert_eq!(
                mask.plan_write(completed_face, completed_level, false),
                WritePlan::WriteStaging
            );
        }
    }
}

#[test]
fn successful_whole_overwrite_commits_only_its_face_and_mip() {
    let mut mask = LevelAuthorityMask::new();
    for face in 0..FACE_COUNT {
        for level in 0..15 {
            mask.gpu_wrote(face, level);
        }
    }
    assert_eq!(mask.plan_write(3, 7, true), WritePlan::Overwrite);
    assert!(mask.gpu_holds(3, 7));
    mask.staging_wrote(3, 7);
    assert_eq!(mask.plan_write(3, 7, false), WritePlan::WriteStaging);
    for face in 0..FACE_COUNT {
        for level in 0..15 {
            assert_eq!(mask.gpu_holds(face, level), face != 3 || level != 7);
        }
    }
}

#[test]
fn recreated_staging_is_valid_only_after_successful_retry() {
    let mut mask = LevelAuthorityMask::new();
    let mut coverage = crate::staging_coverage::StagingCoverage::new();
    // Allocation reset coverage before its required readback failed.
    mask.gpu_wrote(0, 2);
    for readback_completed in [false, true] {
        assert!(!coverage.is_full());
        assert_eq!(mask.plan_write(0, 2, false), WritePlan::ReadBackFirst);
        if readback_completed {
            coverage.mark_full();
            mask.staging_wrote(0, 2);
        }
        assert_eq!(coverage.is_full(), readback_completed);
        assert_eq!(mask.gpu_holds(0, 2), !readback_completed);
    }
    assert_eq!(mask.plan_write(0, 2, false), WritePlan::WriteStaging);
}

#[test]
fn a_staging_commit_outside_the_mask_changes_no_claim() {
    let mut mask = LevelAuthorityMask::new();
    for face in 0..FACE_COUNT {
        for level in 0..15 {
            mask.gpu_wrote(face, level);
        }
    }
    mask.staging_wrote(FACE_COUNT, 0);
    mask.staging_wrote(0, u32::BITS as usize);
    mask.staging_wrote(u32::MAX, usize::MAX);
    for face in 0..FACE_COUNT {
        for level in 0..15 {
            assert!(mask.gpu_holds(face, level));
        }
    }
}

/// A GPU write after an upload makes the GPU's copy newer than what the upload carries.
#[test]
fn a_claim_after_an_upload_supersedes_it() {
    let mut mask = LevelAuthorityMask::new();
    let upload = mask.number_upload();
    assert!(!mask.claimed_after(0, 0, upload), "nothing claimed yet");
    mask.gpu_wrote(0, 0);
    assert!(mask.claimed_after(0, 0, upload));
}

/// An upload scheduled while a claim stands lands over the claim's write.
///
/// A `ColorFill` of an offscreen-plain surface a `StretchRect` wrote uploads
/// its rect with the claim kept, so a retry of that upload is still in
/// application order with the copy under it.
#[test]
fn a_claim_before_an_upload_does_not_supersede_it() {
    let mut mask = LevelAuthorityMask::new();
    mask.gpu_wrote(0, 0);
    let upload = mask.number_upload();
    assert!(mask.gpu_holds(0, 0), "the claim stands");
    assert!(!mask.claimed_after(0, 0, upload));
    mask.gpu_wrote(0, 0);
    assert!(
        mask.claimed_after(0, 0, upload),
        "a second claim after the upload supersedes it"
    );
}

/// A claim a later CPU write released no longer stands between the retry and the GPU.
#[test]
fn a_released_claim_supersedes_nothing() {
    let mut mask = LevelAuthorityMask::new();
    let upload = mask.number_upload();
    mask.gpu_wrote(0, 1);
    mask.staging_wrote(0, 1);
    assert!(!mask.claimed_after(0, 1, upload));
}

/// Only the subresource the claim names supersedes its uploads.
#[test]
fn a_claim_supersedes_only_its_own_subresource() {
    let mut mask = LevelAuthorityMask::new();
    let first = mask.number_upload();
    let second = mask.number_upload();
    mask.gpu_wrote(2, 3);
    assert!(mask.claimed_after(2, 3, first));
    assert!(mask.claimed_after(2, 3, second));
    for (face, level) in [(1, 3), (3, 3), (2, 2), (2, 4), (0, 0)] {
        assert!(
            !mask.claimed_after(face, level, first),
            "face {face} level {level}"
        );
    }
}

/// The clock wraps, and an upload numbered just before the wrap still precedes a claim after it.
#[test]
fn the_write_clock_compares_across_its_wrap() {
    let mut mask = LevelAuthorityMask::new();
    mask.clock = u32::MAX - 1;
    let upload = mask.number_upload();
    assert_eq!(upload, u32::MAX);
    mask.gpu_wrote(0, 0);
    assert!(mask.claimed_after(0, 0, upload), "the claim reads 1");
    let later = mask.number_upload();
    assert!(!mask.claimed_after(0, 0, later));
}

/// A CPU read of a texture drawn on the GPU leaves a declined write before it retryable.
///
/// The read presumes passes drew into the level and plans a read back, but
/// it records no GPU write, so the retry of the write's declined upload
/// stands and reaches the GPU before the read back.
#[test]
fn a_presumed_claim_supersedes_no_upload() {
    let mut mask = LevelAuthorityMask::new();
    let write = mask.number_upload();
    mask.gpu_presumed(0, 0);
    assert!(
        !mask.claimed_after(0, 0, write),
        "the presumed claim drops the declined write"
    );
    assert_eq!(mask.plan_write(0, 0, false), WritePlan::ReadBackFirst);
    assert!(mask.presumed(0, 0));
}

/// A presumption over a recorded GPU write keeps that write's time.
#[test]
fn a_presumption_keeps_a_recorded_claim_standing() {
    let mut mask = LevelAuthorityMask::new();
    let write = mask.number_upload();
    mask.gpu_wrote(0, 0);
    mask.gpu_presumed(0, 0);
    assert!(!mask.presumed(0, 0));
    assert!(mask.claimed_after(0, 0, write));
}

/// A recorded GPU write over a presumption supersedes the uploads before it.
#[test]
fn a_recorded_claim_replaces_a_presumption() {
    let mut mask = LevelAuthorityMask::new();
    let write = mask.number_upload();
    mask.gpu_presumed(0, 0);
    mask.gpu_wrote(0, 0);
    assert!(!mask.presumed(0, 0));
    assert!(mask.claimed_after(0, 0, write));
}

/// A presumption does not bring back the time of a claim a staging write released.
#[test]
fn a_presumption_does_not_revive_a_released_claim() {
    let mut mask = LevelAuthorityMask::new();
    let write = mask.number_upload();
    mask.gpu_wrote(0, 2);
    mask.staging_wrote(0, 2);
    mask.gpu_presumed(0, 2);
    assert!(!mask.claimed_after(0, 2, write));
}

/// A staging write releases a presumption as it releases any claim.
#[test]
fn a_staging_write_releases_a_presumption() {
    let mut mask = LevelAuthorityMask::new();
    mask.gpu_presumed(1, 3);
    mask.staging_wrote(1, 3);
    assert!(!mask.gpu_holds(1, 3));
    assert!(!mask.presumed(1, 3));
    assert_eq!(mask.plan_write(1, 3, false), WritePlan::WriteStaging);
}

/// A presumption of a subresource past the mask claims nothing.
#[test]
fn a_presumption_past_the_mask_claims_nothing() {
    let mut mask = LevelAuthorityMask::new();
    mask.gpu_presumed(FACE_COUNT, 0);
    mask.gpu_presumed(0, u32::BITS as usize);
    assert!(!mask.gpu_holds(FACE_COUNT, 0));
    assert!(!mask.presumed(0, u32::BITS as usize));
}

/// A binding that ended after an upload drew over it, and the retry yields.
#[test]
fn a_draw_stamp_after_an_upload_supersedes_it() {
    let mut mask = LevelAuthorityMask::new();
    let write = mask.number_upload();
    mask.gpu_drew(0, 0);
    assert!(
        mask.claimed_after(0, 0, write),
        "a pass drawn after the upload does not drop its retry"
    );
    assert!(!mask.gpu_holds(0, 0), "the stamp claims nothing");
}

/// A binding that ended before the upload is under it.
#[test]
fn a_draw_stamp_before_an_upload_does_not_supersede_it() {
    let mut mask = LevelAuthorityMask::new();
    mask.gpu_drew(0, 1);
    let write = mask.number_upload();
    assert!(!mask.claimed_after(0, 1, write));
}

/// A staging write after a draw does not undo the draw.
#[test]
fn a_draw_stamp_outlives_a_staging_write() {
    let mut mask = LevelAuthorityMask::new();
    let write = mask.number_upload();
    mask.gpu_drew(0, 0);
    mask.staging_wrote(0, 0);
    assert!(mask.claimed_after(0, 0, write));
}

/// A draw stamp supersedes the uploads of its own subresource alone.
#[test]
fn a_draw_stamp_supersedes_only_its_own_subresource() {
    let mut mask = LevelAuthorityMask::new();
    let write = mask.number_upload();
    mask.gpu_drew(4, 2);
    assert!(mask.claimed_after(4, 2, write));
    for (face, level) in [(0, 0), (3, 2), (5, 2), (4, 1), (4, 3)] {
        assert!(
            !mask.claimed_after(face, level, write),
            "face {face} level {level}"
        );
    }
}

/// Subresources the stamp's storage grew over carry no stamp, even across the clock's wrap.
#[test]
fn an_unstamped_subresource_reads_no_draw_across_the_wrap() {
    let mut mask = LevelAuthorityMask::new();
    mask.clock = u32::MAX - 1;
    let write = mask.number_upload();
    assert_eq!(write, u32::MAX);
    mask.gpu_drew(0, 3);
    assert!(mask.claimed_after(0, 3, write), "the stamp reads 1");
    assert!(
        !mask.claimed_after(0, 0, write),
        "an unstamped subresource reads as a stamp"
    );
}

/// A draw stamp past the mask stamps nothing.
#[test]
fn a_draw_stamp_past_the_mask_stamps_nothing() {
    let mut mask = LevelAuthorityMask::new();
    let write = mask.number_upload();
    mask.gpu_drew(FACE_COUNT, 0);
    mask.gpu_drew(0, u32::BITS as usize);
    assert!(!mask.claimed_after(FACE_COUNT, 0, write));
    assert!(!mask.claimed_after(0, u32::BITS as usize, write));
}

/// A subresource past the mask is never claimed, so nothing supersedes its uploads.
#[test]
fn a_subresource_past_the_mask_is_never_superseded() {
    let mut mask = LevelAuthorityMask::new();
    let upload = mask.number_upload();
    mask.gpu_wrote(FACE_COUNT, 0);
    mask.gpu_wrote(0, u32::BITS as usize);
    assert!(!mask.claimed_after(FACE_COUNT, 0, upload));
    assert!(!mask.claimed_after(0, u32::BITS as usize, upload));
}
