//! Unit tests for the software cursor's pure decisions.
//!
//! `sprite_origin` turns a pointer position and a sprite's geometry into the
//! overlay window's frame origin, in Cocoa's bottom-left screen coordinates.
//! `overlay_visible` folds the visibility inputs into one answer, and the
//! tests pin that every blocker hides the sprite on its own. `rect_contains`
//! is the pointer-inside-the-client-area test, with its half-open edges,
//! `pointer_captured` reads the hit test for another process's window over
//! the game, and `peak_changed` decides which headroom moves re-render the
//! sprite: the 5% rule the log uses, plus the `1.0` boundary where the frame
//! switches pipelines.

use objc2_core_foundation::{CGPoint, CGRect, CGSize};

use super::{
    Sprite, SpriteGeometry, VisibilityInputs, overlay_visible, peak_changed, pointer_captured,
    rect_contains, sprite_origin,
};

fn geometry() -> SpriteGeometry {
    SpriteGeometry {
        width: 32.0,
        height: 32.0,
        hotspot_x: 4.0,
        hotspot_y: 6.0,
        scale: 2.0,
    }
}

#[test]
fn sprite_origin_puts_the_hotspot_under_the_pointer() {
    // The hotspot is 6 pt below the sprite's top; the window's origin is its
    // bottom, 26 pt below the pointer, and 4 pt to the left.
    assert_eq!(sprite_origin((100.0, 200.0), &geometry()), (96.0, 174.0));
}

#[test]
fn sprite_origin_with_a_zero_hotspot_hangs_the_sprite_below_the_pointer() {
    let geometry = SpriteGeometry {
        hotspot_x: 0.0,
        hotspot_y: 0.0,
        ..geometry()
    };
    assert_eq!(sprite_origin((100.0, 200.0), &geometry), (100.0, 168.0));
}

#[test]
fn sprite_geometry_is_in_points_not_sprite_pixels() {
    let sprite = Sprite {
        width: 64,
        height: 48,
        x_hotspot: 8,
        y_hotspot: 12,
        scale: 2,
        pixels: Box::new([]),
    };
    assert_eq!(
        SpriteGeometry::of(&sprite, 2),
        SpriteGeometry {
            width: 32.0,
            height: 24.0,
            hotspot_x: 4.0,
            hotspot_y: 6.0,
            scale: 2.0,
        }
    );
}

#[test]
fn sprite_geometry_divides_by_the_retina_factor_not_the_sprite_scale() {
    // `cursor.scale = 2` on a non-retina prefix: winemac shows the 64 px
    // hardware cursor at 64 pt, and so must the overlay.
    let sprite = Sprite {
        width: 64,
        height: 64,
        x_hotspot: 8,
        y_hotspot: 8,
        scale: 2,
        pixels: Box::new([]),
    };
    assert_eq!(
        SpriteGeometry::of(&sprite, 1),
        SpriteGeometry {
            width: 64.0,
            height: 64.0,
            hotspot_x: 8.0,
            hotspot_y: 8.0,
            scale: 1.0,
        }
    );
    // An unpublished layer scale reads as 1.
    assert_eq!(
        SpriteGeometry::of(&sprite, 0),
        SpriteGeometry::of(&sprite, 1)
    );
}

#[test]
fn overlay_shows_only_when_wanted_active_and_inside() {
    let shown =
        VisibilityInputs::WANTED | VisibilityInputs::APP_ACTIVE | VisibilityInputs::POINTER_INSIDE;
    assert!(overlay_visible(shown));
    assert!(!overlay_visible(shown - VisibilityInputs::WANTED));
    assert!(!overlay_visible(shown - VisibilityInputs::APP_ACTIVE));
    assert!(!overlay_visible(shown - VisibilityInputs::POINTER_INSIDE));
}

#[test]
fn an_occluded_or_miniaturized_game_window_hides_the_overlay() {
    let shown =
        VisibilityInputs::WANTED | VisibilityInputs::APP_ACTIVE | VisibilityInputs::POINTER_INSIDE;
    assert!(!overlay_visible(shown | VisibilityInputs::OCCLUDED));
    assert!(!overlay_visible(shown | VisibilityInputs::MINIATURIZED));
    assert!(!overlay_visible(VisibilityInputs::empty()));
}

#[test]
fn a_foreign_window_over_the_client_is_a_capture_and_our_own_is_not() {
    // The screenshot crosshair: inside the client rectangle, another process's
    // window answers the hit test.
    assert!(pointer_captured(true, false, false));
    // The game window itself, and a dialog of this process over it.
    assert!(!pointer_captured(true, true, true));
    assert!(!pointer_captured(true, false, true));
    // Outside the client rectangle nothing is captured, whatever is there.
    assert!(!pointer_captured(false, false, false));
    assert!(!pointer_captured(false, true, true));
}

#[test]
fn rect_contains_is_half_open() {
    let rect = CGRect {
        origin: CGPoint { x: 10.0, y: 20.0 },
        size: CGSize {
            width: 100.0,
            height: 50.0,
        },
    };
    assert!(rect_contains(rect, CGPoint { x: 10.0, y: 20.0 }));
    assert!(rect_contains(rect, CGPoint { x: 109.9, y: 69.9 }));
    assert!(!rect_contains(rect, CGPoint { x: 110.0, y: 30.0 }));
    assert!(!rect_contains(rect, CGPoint { x: 50.0, y: 70.0 }));
    assert!(!rect_contains(rect, CGPoint { x: 9.9, y: 30.0 }));
}

#[test]
fn peak_changes_follow_the_five_percent_rule() {
    assert!(!peak_changed(2.0, 2.0));
    assert!(!peak_changed(2.0, 2.08));
    assert!(peak_changed(2.0, 2.2));
    assert!(peak_changed(2.0, 1.8));
}

#[test]
fn crossing_the_passthrough_boundary_always_re_renders() {
    // 1.0 to 1.02 is well under 5%, but the frame switches from the
    // pass-through to the BT.2446 pipeline there and the sprite must follow.
    assert!(peak_changed(1.0, 1.02));
    assert!(peak_changed(1.02, 1.0));
    assert!(!peak_changed(1.01, 1.02));
}

fn attachment(view: usize) -> std::sync::Arc<super::Attachment> {
    super::attachment::register(
        view,
        view + 8,
        &super::attachment::AttachLatches {
            hwnd: 0x40,
            flags: super::attachment::AttachFlags::empty(),
            color_space: mtld3d_shared::mtl::ColorSpacePolicy::Passthrough,
            pacing_bits: 0,
            backing_scale: 1,
            backing_scale_sink: 0,
            cursor_kick_sink: 0,
            client_surface_request_sink: 0,
            screen_sizes_sink: 0,
            client_surface: 0,
        },
    )
}

fn request(hash: u64) -> mtld3d_shared::SetCursorOverlayParams {
    mtld3d_shared::SetCursorOverlayParams {
        hash,
        pixels_ptr: 0,
        pixels_len: 4,
        width: 1,
        height: 1,
        x_hotspot: 0,
        y_hotspot: 0,
        scale: 1,
        flags: mtld3d_shared::mtl::CursorOverlayFlags::VISIBLE,
        pad0: 0,
        view_handle: mtld3d_shared::MetalHandle::NULL,
        pos_x: 0,
        pos_y: 0,
        guest_width: 0,
        guest_height: 0,
    }
}

#[test]
fn concurrent_updates_keep_owner_mode_and_sprite_together() {
    use std::sync::Mutex;
    let view_a = super::attachment::test_address_block();
    let view_b = view_a + 0x1000;
    let a = attachment(view_a);
    let b = attachment(view_b);
    let shared = Mutex::new(super::Shared::default());
    std::thread::scope(|scope| {
        for (view, hash) in [(view_a, 10), (view_b, 20)] {
            let shared = &shared;
            scope.spawn(move || {
                for _ in 0..500 {
                    assert!(
                        shared
                            .lock()
                            .unwrap()
                            .update(view, &request(hash), Some(&[255; 4]))
                    );
                }
            });
        }
        for _ in 0..500 {
            let snapshot = shared.lock().unwrap().snapshot();
            if let Some(owner) = snapshot.owner {
                assert_eq!(
                    snapshot.hash,
                    if std::sync::Arc::ptr_eq(&owner, &a) {
                        10
                    } else {
                        20
                    }
                );
                assert!(snapshot.sprite.is_some());
            }
        }
    });
    assert!(super::attachment::unregister(view_a).is_some());
    assert!(super::attachment::unregister(view_b).is_some());
    assert!(!std::sync::Arc::ptr_eq(&a, &b));
}

#[test]
fn detached_owner_cannot_clear_a_new_owner_or_a_reused_address() {
    let view_a = super::attachment::test_address_block();
    let view_b = view_a + 0x1000;
    let a = attachment(view_a);
    let b = attachment(view_b);
    let mut shared = super::Shared::default();
    assert!(shared.update(view_a, &request(1), Some(&[1; 4])));
    let retired = super::attachment::unregister(view_a).unwrap();
    assert!(shared.update(view_b, &request(2), Some(&[2; 4])));
    assert!(!shared.detach(&retired));
    assert!(std::sync::Arc::ptr_eq(shared.owner.as_ref().unwrap(), &b));
    let new_a = attachment(view_a);
    assert!(shared.update(view_a, &request(3), Some(&[3; 4])));
    assert!(!shared.detach(&a));
    assert!(std::sync::Arc::ptr_eq(
        shared.owner.as_ref().unwrap(),
        &new_a
    ));
    assert_eq!(shared.hash, 3);
    super::attachment::unregister(view_a);
    super::attachment::unregister(view_b);
}

#[test]
fn admission_after_unregister_fails_and_hardware_takeover_clears_the_sprite() {
    use mtld3d_shared::mtl::CursorOverlayFlags;
    let view_a = super::attachment::test_address_block();
    let view_b = view_a + 0x1000;
    let a = attachment(view_a);
    attachment(view_b);
    let mut shared = super::Shared::default();
    assert!(shared.update(view_a, &request(1), Some(&[1; 4])));
    let mut hardware = request(0);
    hardware.flags |= CursorOverlayFlags::HARDWARE;
    assert!(shared.update(view_b, &hardware, None));
    let snapshot = shared.snapshot();
    assert!(snapshot.flags.contains(CursorOverlayFlags::HARDWARE));
    assert!(snapshot.sprite.is_none());
    assert_eq!(snapshot.hash, 0);
    assert!(!shared.detach(&a));
    // An unchanged software hash must retake ownership after a hardware takeover.
    assert!(shared.update(view_a, &request(1), None));
    assert!(shared.snapshot().sprite.is_some());
    super::attachment::unregister(view_a);
    assert!(!shared.update(view_a, &request(1), None));
    assert!(shared.detach(&a));
    super::attachment::unregister(view_b);
}

#[test]
fn rejected_upload_preserves_the_previous_request_and_reentrant_apply_stays_pending() {
    let view_a = super::attachment::test_address_block();
    attachment(view_a);
    let mut shared = super::Shared::default();
    assert!(shared.update(view_a, &request(1), Some(&[1; 4])));
    let first = shared.snapshot();
    assert!(!shared.update(view_a, &request(2), None));
    assert_eq!(shared.hash, 1);
    assert!(shared.update(view_a, &request(2), Some(&[2; 4])));
    shared.applied(first.revision, true);
    assert!(
        shared.pending,
        "an old apply cannot settle a reentrant update"
    );
    shared.applied(shared.revision, false);
    assert!(
        shared.pending,
        "creation or drawing failures retain the request"
    );
    shared.applied(shared.revision, true);
    assert!(!shared.pending);
    super::attachment::unregister(view_a);
}

#[test]
fn identical_requests_preserve_retries_without_resubmitting_completed_state() {
    let view_a = super::attachment::test_address_block();
    let view_b = view_a + 0x1000;
    attachment(view_a);
    attachment(view_b);
    let mut shared = super::Shared::default();
    assert!(shared.update(view_a, &request(1), Some(&[1; 4])));
    let first = shared.revision;
    assert!(shared.update(view_a, &request(1), None));
    assert!(shared.pending, "the first apply still needs to complete");
    assert_eq!(shared.revision, first);
    shared.applied(first, false);
    assert!(shared.update(view_a, &request(1), None));
    assert!(shared.pending, "an unchanged request retries failed work");
    shared.applied(first, true);
    assert!(shared.update(view_a, &request(1), None));
    assert!(
        !shared.pending,
        "completed identical state needs no dispatch"
    );
    let mut hidden = request(1);
    hidden
        .flags
        .remove(mtld3d_shared::mtl::CursorOverlayFlags::VISIBLE);
    assert!(shared.update(view_a, &hidden, None));
    assert!(shared.update(view_a, &request(1), None));
    assert!(shared.pending, "a coalesced hide and show still applies");
    let revision = shared.revision;
    assert!(shared.update(view_b, &request(1), None));
    assert!(
        shared.revision > revision,
        "the same hash can have a new owner"
    );
    super::attachment::unregister(view_a);
    super::attachment::unregister(view_b);
}

#[test]
fn hardware_only_visibility_needs_no_overlay_but_software_handoff_does() {
    use mtld3d_shared::mtl::CursorOverlayFlags;
    let view_a = super::attachment::test_address_block();
    let owner = attachment(view_a);
    let mut shared = super::Shared::default();
    let mut hardware = request(0);
    hardware.flags |= CursorOverlayFlags::HARDWARE;
    assert!(shared.update(view_a, &hardware, None));
    assert!(!shared.pending);
    hardware.flags.remove(CursorOverlayFlags::VISIBLE);
    assert!(shared.update(view_a, &hardware, None));
    assert!(!shared.pending);
    assert!(std::sync::Arc::ptr_eq(
        shared.owner.as_ref().unwrap(),
        &owner
    ));
    assert!(shared.update(view_a, &request(1), Some(&[1; 4])));
    shared.applied(shared.revision, false); // The old software draw may need clearing.
    assert!(shared.update(view_a, &hardware, None));
    assert!(
        shared.pending,
        "hardware takeover must clear the software overlay"
    );
    assert!(shared.update(view_a, &hardware, None));
    assert!(
        shared.pending,
        "unchanged hardware state retries a failed clear"
    );
    super::attachment::unregister(view_a);
}

#[test]
fn native_hide_without_a_sprite_wakes_main_and_retires_with_its_device() {
    use mtld3d_shared::mtl::CursorOverlayFlags;
    let view_a = super::attachment::test_address_block();
    let owner = attachment(view_a);
    let mut shared = super::Shared::default();
    let mut native = request(0);
    native.flags = CursorOverlayFlags::HARDWARE | CursorOverlayFlags::NATIVE_HIDDEN;
    assert!(shared.update(view_a, &native, None));
    assert!(
        shared.pending,
        "a native hide must wake main without an overlay"
    );
    let snapshot = shared.snapshot();
    assert!(snapshot.sprite.is_none());
    assert!(snapshot.flags.contains(CursorOverlayFlags::NATIVE_HIDDEN));
    shared.applied(snapshot.revision, true);
    assert!(!shared.pending);
    native.flags = CursorOverlayFlags::HARDWARE;
    assert!(shared.update(view_a, &native, None));
    assert!(
        shared.pending,
        "show must reconcile pointer capture on main"
    );
    assert!(shared.detach(&owner));
    assert!(shared.snapshot().flags.is_empty());
    assert!(shared.pending, "detach must reconcile the retired owner");
    super::attachment::unregister(view_a);
}

fn content(hash: u64) -> super::Content {
    super::Content::Sprite {
        hash,
        mode: super::LayerMode::Sdr,
        peak: 1.0,
        geometry: geometry(),
        gamma_layer: 0,
        gamma_revision: 0,
    }
}

#[test]
fn allocation_and_encoding_failures_retry_only_on_the_next_opportunity() {
    let mut state = super::ContentState::default();
    for stage in [
        "texture",
        "drawable",
        "command buffer",
        "pipeline",
        "encoder",
    ] {
        let mut calls = 0;
        assert!(
            !state.ensure(content(1), |_, _, _| {
                calls += 1;
                false
            }),
            "{stage}"
        );
        assert_eq!(calls, 1, "no immediate retry loop at {stage}");
        assert!(state.current().is_none());
    }
    assert!(state.ensure(content(1), |_, _, result| {
        result.store(super::COMPLETED, std::sync::atomic::Ordering::Release);
        true
    }));
    assert!(state.completed());
}

#[test]
fn completion_failure_retries_and_stale_callbacks_cannot_invalidate_a_new_submission() {
    use std::sync::atomic::Ordering;
    let mut state = super::ContentState::default();
    let mut old_result = None;
    assert!(state.ensure(content(1), |_, _, result| {
        old_result = Some(result);
        true
    }));
    assert!(!state.completed());
    let old_result = old_result.unwrap();
    old_result.store(super::FAILED, Ordering::Release);
    assert!(state.current().is_none());
    assert!(state.ensure(content(1), |_, _, result| {
        result.store(super::COMPLETED, Ordering::Release);
        true
    }));
    old_result.store(super::FAILED, Ordering::Release);
    assert!(state.completed());
    state.invalidate(); // Owner or colorspace handoff, even with the same sprite hash.
    assert!(state.ensure(content(1), |_, _, result| {
        result.store(super::COMPLETED, Ordering::Release);
        true
    }));
    old_result.store(super::FAILED, Ordering::Release);
    assert_eq!(state.current(), Some(&content(1)));
}

#[test]
fn sprite_geometry_invalidates_content_even_if_hash_and_color_mode_match() {
    let mut state = super::ContentState::default();
    assert!(state.ensure(content(1), |_, _, _| true));
    let changed = || super::Content::Sprite {
        hash: 1,
        mode: super::LayerMode::Sdr,
        peak: 1.0,
        geometry: SpriteGeometry {
            width: 64.0,
            scale: 1.0,
            ..geometry()
        },
        gamma_layer: 0,
        gamma_revision: 0,
    };
    let mut draws = 0;
    assert!(state.ensure(changed(), |_, _, _| {
        draws += 1;
        true
    }));
    assert_eq!(draws, 1);
    assert!(state.ensure(changed(), |_, _, _| {
        draws += 1;
        true
    }));
    assert_eq!(draws, 1, "matching submitted content is reused");
    assert!(!state.ensure(super::Content::Transparent, |_, _, _| false));
    assert!(
        state.current().is_none(),
        "a refused clear never becomes cached transparency"
    );
}

#[test]
fn same_mode_color_handoffs_compare_profile_format_and_edr_independently() {
    use objc2_core_graphics::{CGColorSpace, kCGColorSpaceDisplayP3, kCGColorSpaceSRGB};
    use objc2_metal::MTLPixelFormat;

    // SAFETY: immutable CoreGraphics names supplied by the framework.
    let srgb_name = unsafe { kCGColorSpaceSRGB };
    // SAFETY: immutable CoreGraphics name supplied by the framework.
    let p3_name = unsafe { kCGColorSpaceDisplayP3 };
    let srgb = CGColorSpace::with_name(Some(srgb_name)).unwrap();
    let p3 = CGColorSpace::with_name(Some(p3_name)).unwrap();
    let current = super::LayerConfiguration {
        format: MTLPixelFormat::BGRA8Unorm,
        colorspace: Some(&srgb),
        edr: false,
    };
    let mut next = super::LayerConfiguration {
        format: MTLPixelFormat::BGRA8Unorm,
        colorspace: Some(&p3),
        edr: false,
    };
    assert_ne!(current, next, "two SDR profiles still require invalidation");
    next.colorspace = Some(&srgb);
    assert_eq!(current, next);
    next.format = MTLPixelFormat::RGBA16Float;
    assert_ne!(current, next);
    next.format = current.format;
    next.edr = true;
    assert_ne!(current, next);
    next.edr = false;
    next.colorspace = None;
    assert_ne!(current, next);
}

#[test]
fn hardware_show_is_not_overwritten_by_a_stale_native_hide() {
    use mtld3d_shared::mtl::CursorOverlayFlags;
    let view_a = super::attachment::test_address_block();
    let _owner = attachment(view_a);
    let mut shared = super::Shared::default();
    let mut hardware = request(0);
    hardware.flags = CursorOverlayFlags::HARDWARE | CursorOverlayFlags::NATIVE_HIDDEN;
    assert!(shared.update(view_a, &hardware, None));
    let hidden = shared.snapshot();

    // The game has shown its HCURSOR, but Present has not sampled that yet.
    hardware.flags |= CursorOverlayFlags::VISIBLE;
    assert!(shared.update(view_a, &hardware, None));
    let shown_before_poll = shared.snapshot();
    hardware.flags.remove(CursorOverlayFlags::NATIVE_HIDDEN);
    assert!(shared.update(view_a, &hardware, None));
    let shown_after_poll = shared.snapshot();

    for snapshot in [hidden, shown_before_poll, shown_after_poll] {
        assert!(snapshot.sprite.is_none());
        assert!(
            !super::native_blank_needed(snapshot.flags),
            "a delayed hardware snapshot must never replace Wine's cursor"
        );
    }
    super::attachment::unregister(view_a);
}

#[test]
fn software_native_hide_still_selects_the_blank() {
    use mtld3d_shared::mtl::CursorOverlayFlags;
    assert!(super::native_blank_needed(
        CursorOverlayFlags::NATIVE_HIDDEN
    ));
    assert!(super::native_blank_needed(
        CursorOverlayFlags::VISIBLE | CursorOverlayFlags::NATIVE_HIDDEN
    ));
    assert!(!super::native_blank_needed(CursorOverlayFlags::VISIBLE));
}

#[test]
fn guest_to_screen_point_maps_and_flips_y_inside_letterboxed_client() {
    use objc2_core_foundation::{CGPoint, CGRect, CGSize};
    let client = CGRect {
        origin: CGPoint { x: 120.0, y: 0.0 },
        size: CGSize {
            width: 1488.0,
            height: 1116.0,
        },
    };
    let top_left = super::guest_to_screen_point(client, (0, 0), (800, 600));
    assert!((top_left.x - 120.0).abs() < 1e-6);
    assert!((top_left.y - 1116.0).abs() < 1e-6);

    let center = super::guest_to_screen_point(client, (400, 300), (800, 600));
    assert!((center.x - (120.0 + 744.0)).abs() < 1e-6);
    assert!((center.y - 558.0).abs() < 1e-6);

    let bottom_right = super::guest_to_screen_point(client, (800, 600), (800, 600));
    assert!((bottom_right.x - (120.0 + 1488.0)).abs() < 1e-6);
    assert!(bottom_right.y.abs() < 1e-6);

    let parked = super::guest_to_screen_point(client, (-800, 1200), (800, 600));
    assert!((parked.x - (120.0 - 1488.0)).abs() < 1e-6);
    assert!((parked.y + 1116.0).abs() < 1e-6);
}

#[test]
fn position_updates_advance_revision_and_pend_apply() {
    use mtld3d_shared::mtl::CursorOverlayFlags;
    let view_a = super::attachment::test_address_block();
    let _owner = attachment(view_a);
    let mut shared = super::Shared::default();
    let mut req = request(42);
    req.flags = CursorOverlayFlags::VISIBLE | CursorOverlayFlags::HAS_POSITION;
    req.pos_x = 100;
    req.pos_y = 200;
    req.guest_width = 800;
    req.guest_height = 600;
    assert!(shared.update(view_a, &req, Some(&[255; 4])));
    let snap1 = shared.snapshot();
    assert_eq!(snap1.pos, Some((100, 200)));
    assert_eq!(snap1.guest_size, (800, 600));
    shared.applied(snap1.revision, true);
    assert!(!shared.pending);

    req.pos_x = 250;
    assert!(shared.update(view_a, &req, None));
    assert!(shared.pending);
    let snap2 = shared.snapshot();
    assert_eq!(snap2.pos, Some((250, 200)));
    assert!(snap2.revision > snap1.revision);

    // Without the flag the sprite follows the pointer, whatever the fields hold.
    req.flags = CursorOverlayFlags::VISIBLE;
    assert!(shared.update(view_a, &req, None));
    let snap3 = shared.snapshot();
    assert_eq!(snap3.pos, None);
    assert_eq!(snap3.guest_size, (0, 0));
    super::attachment::unregister(view_a);
}

#[test]
fn a_placed_sprite_is_clipped_to_the_picture_and_a_following_one_is_not() {
    use objc2_quartz_core::CALayer;
    // A 4:3 picture between the bars of a 1728x1117 window.
    let picture = CGRect {
        origin: CGPoint { x: 120.0, y: 0.0 },
        size: CGSize {
            width: 1488.0,
            height: 1117.0,
        },
    };
    let clip = CALayer::new();
    clip.setAnchorPoint(CGPoint { x: 0.0, y: 0.0 });
    let host = CALayer::new();
    host.addSublayer(&clip);
    let sprite = CALayer::new();
    sprite.setAnchorPoint(CGPoint { x: 0.0, y: 0.0 });
    clip.addSublayer(&sprite);
    // Just left of the picture, on the bar.
    let parked = CGPoint { x: 90.0, y: 500.0 };
    sprite.setPosition(parked);

    for placed in [None, Some(picture), None] {
        super::clip_sprite(&clip, placed);
        assert_eq!(clip.masksToBounds(), placed.is_some());
        assert_eq!(
            sprite.convertPoint_toLayer(CGPoint::default(), Some(&host)),
            parked,
            "the clip leaves the sprite where it was put"
        );
        if placed.is_some() {
            assert_eq!(clip.frame(), picture, "nothing shows outside the picture");
        }
    }
}
