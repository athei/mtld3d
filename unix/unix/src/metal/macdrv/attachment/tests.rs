//! Unit tests for the attachment registry: one record per attached view.
//!
//! No `AppKit` runs here. The view, layer and window addresses are opaque
//! numbers the registry only ever compares, and the PE-side sinks are
//! local atomics whose addresses stand in for the device-owned box, so
//! the publish helpers write into real words the test can read back. Every
//! test takes the addresses it registers from a block `test_address_block`
//! hands it alone, and the test that looks records up by window takes that
//! window from its block too, since the registry is one map for the process
//! and the tests run in parallel.
//!
//! What they pin is that two records coexist and are torn down one at a
//! time, that each record seeds and carries its own derived state, that the
//! present-geometry streaks are independent, that nothing is written into a
//! sink once its record is unregistered, that the screen-sizes sink holds the
//! word the record remembers after every publication, that a view address
//! handed out again names a new record rather than the old one, and that a
//! Reset's re-pacing makes one record's reconciliation due at once, defers to
//! a refresh already in flight, and leaves the other records' cadence alone.
//! They also pin which client surface a window's departing device hands the
//! window to: the newest live record's on that window that holds one, and
//! only once that record's device has submitted a frame. Every attached
//! record with a surface and a request word asks after its first frame, but
//! only the newest one is asked to show its surface again when Wine hides its
//! client view. They pin, too, when a window that reads visible counts as
//! displaying nothing: after a run of undisplayed paced presents, until the
//! next displayed one. And they pin that a record following its view into
//! another window takes that window's occlusion in place of the old one's,
//! and that a view in no window clears both the window and the occlusion.
//! Last, they pin the present clock: its rate and the display's rate written
//! apart into one word; its tick schedule, computed from its start without
//! drift, a frame on the first tick at or after it was ready and after the
//! previous frame's, a restart on a new rate or an index about to overflow,
//! and one schedule per record; and the two drop rules, a clock that outruns
//! the display shows one frame per refresh, and a frame a period late gives
//! way to a newer one.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use mtld3d_shared::{
    mtl::{ClientSurfaceRequest, ColorSpacePolicy},
    render_size::ScreenSizes,
};

use super::{
    AttachFlags, AttachLatches, Attachment, ClockSchedule, HEADROOM_REFRESH_PRESENTS,
    NewestSurface, UNDISPLAYED_PACED_LIMIT, find, find_by_layer, gives_way, live, next_clock_tick,
    next_unshown_release, publish_backing_scale, publish_screen_sizes, register,
    request_client_surface, request_cursor_kick_all, retain_newest_surface_on, takes_refresh,
    test_address_block, undisplayed_run_edge, unregister,
};
use crate::metal::{
    command::PresentGeometry,
    layer::{PresentClock, PresentPacing, pack_pacing},
};

/// A 59.94 Hz clock, 60000/1001 in micro-hertz.
const NTSC_CLOCK: PresentClock = PresentClock {
    rate_micro_hz: 59_940_060,
    display_micro_hz: 120_000_000,
};

/// A 50 Hz clock: 20 ms between ticks.
const PAL_CLOCK: PresentClock = PresentClock {
    rate_micro_hz: 50_000_000,
    display_micro_hz: 120_000_000,
};

fn latches(
    flags: AttachFlags,
    backing_scale: u32,
    sinks: Option<&(AtomicU32, AtomicU32)>,
) -> AttachLatches {
    let (backing_scale_sink, cursor_kick_sink) = sinks.map_or((0, 0), |(scale, kick)| {
        (
            core::ptr::from_ref(scale) as usize,
            core::ptr::from_ref(kick) as usize,
        )
    });
    AttachLatches {
        hwnd: 0x40,
        flags,
        color_space: ColorSpacePolicy::Passthrough,
        pacing_bits: pack_pacing(&PresentPacing {
            vsync_requested: true,
            max_fps: 60,
            mode_hz: 0,
        }),
        backing_scale,
        backing_scale_sink,
        cursor_kick_sink,
        client_surface_request_sink: 0,
        screen_sizes_sink: 0,
        client_surface: 0,
    }
}

fn is_same(a: &Arc<Attachment>, b: &Arc<Attachment>) -> bool {
    Arc::ptr_eq(a, b)
}

#[test]
fn two_attachments_coexist() {
    let view_a = test_address_block();
    let view_b = view_a + 0x1000;

    let a = register(view_a, view_a + 8, &latches(AttachFlags::empty(), 1, None));
    let b = register(view_b, view_b + 8, &latches(AttachFlags::empty(), 2, None));
    assert!(is_same(&find(view_a).expect("A is live"), &a));
    assert!(is_same(&find(view_b).expect("B is live"), &b));
    let live_views: Vec<usize> = live().iter().map(|att| att.view()).collect();
    assert!(live_views.contains(&view_a) && live_views.contains(&view_b));
    assert_eq!(a.backing_scale(), 1, "A keeps what its own attach latched");
    assert_eq!(b.backing_scale(), 2, "B keeps what its own attach latched");

    unregister(view_a);
    unregister(view_b);
}

#[test]
fn detaching_the_first_leaves_the_second() {
    let view_a = test_address_block();
    let view_b = view_a + 0x1000;

    register(view_a, view_a + 8, &latches(AttachFlags::empty(), 1, None));
    let b = register(view_b, view_b + 8, &latches(AttachFlags::empty(), 1, None));
    assert!(
        unregister(view_a).is_some(),
        "the first device's teardown finds its record"
    );
    assert!(find(view_a).is_none(), "the first record is gone");
    assert!(
        is_same(&find(view_b).expect("the second record is untouched"), &b),
        "the second device keeps its own record"
    );

    unregister(view_b);
}

#[test]
fn detaching_the_second_leaves_the_first() {
    let view_a = test_address_block();
    let view_b = view_a + 0x1000;

    let a = register(
        view_a,
        view_a + 8,
        &latches(AttachFlags::HDR_ACTIVE, 2, None),
    );
    register(view_b, view_b + 8, &latches(AttachFlags::empty(), 1, None));
    a.set_window_occluded(true);
    a.set_headroom(4.0);
    assert!(
        unregister(view_b).is_some(),
        "the second device's teardown finds its record"
    );
    let still_a = find(view_a).expect("the first record is untouched");
    assert!(is_same(&still_a, &a));
    assert!(
        still_a.hdr_active(),
        "the first device's layer mode survives"
    );
    assert!(
        still_a.window_occluded(),
        "the first device's occlusion survives"
    );
    assert_eq!(still_a.headroom().to_bits(), 4.0_f32.to_bits());
    assert_eq!(still_a.backing_scale(), 2);

    unregister(view_a);
}

#[test]
fn an_unknown_view_detaches_nothing() {
    let view = test_address_block();

    let att = register(view, view + 8, &latches(AttachFlags::empty(), 1, None));
    assert!(
        unregister(view + 16).is_none(),
        "another device's teardown finds no record"
    );
    assert!(
        unregister(0).is_none(),
        "a device that never attached finds no record"
    );
    assert!(is_same(&find(view).expect("the record is untouched"), &att));

    unregister(view);
}

#[test]
fn lookup_by_layer_finds_its_own_record() {
    let view_a = test_address_block();
    let layer_a = view_a + 0x100;
    let view_b = view_a + 0x1000;
    let layer_b = view_b + 0x100;

    let a = register(view_a, layer_a, &latches(AttachFlags::empty(), 1, None));
    let b = register(view_b, layer_b, &latches(AttachFlags::empty(), 1, None));
    assert!(is_same(&find_by_layer(layer_a).expect("A by layer"), &a));
    assert!(is_same(&find_by_layer(layer_b).expect("B by layer"), &b));
    assert!(
        find_by_layer(layer_b + 8).is_none(),
        "an unattached layer has no record"
    );
    unregister(view_a);
    assert!(
        find_by_layer(layer_a).is_none(),
        "a detached layer has no record"
    );
    assert!(is_same(
        &find_by_layer(layer_b).expect("B is untouched"),
        &b
    ));

    unregister(view_b);
}

#[test]
fn each_record_seeds_its_own_defaults() {
    let view = test_address_block();

    let pacing = PresentPacing {
        vsync_requested: false,
        max_fps: 144,
        mode_hz: 0,
    };
    let att = register(
        view,
        view + 8,
        &AttachLatches {
            hwnd: 0x40,
            flags: AttachFlags::HDR_ENABLE_REQUESTED | AttachFlags::HDR_ACTIVE,
            color_space: ColorSpacePolicy::Accurate,
            pacing_bits: pack_pacing(&pacing),
            backing_scale: 2,
            backing_scale_sink: 0,
            cursor_kick_sink: 0,
            client_surface_request_sink: 0,
            screen_sizes_sink: 0,
            client_surface: 0,
        },
    );
    assert_eq!(
        att.headroom().to_bits(),
        1.0_f32.to_bits(),
        "the headroom the present pass treats as the identity curve",
    );
    assert!(
        att.last_logged_headroom().is_none(),
        "the first refresh logs a baseline"
    );
    assert!(
        att.begin_headroom_refresh(),
        "the first present queues a refresh"
    );
    assert!(
        !att.begin_headroom_refresh(),
        "one refresh outstanding at a time"
    );
    att.end_headroom_refresh();
    let due_again = (0..=HEADROOM_REFRESH_PRESENTS).any(|_| att.begin_headroom_refresh());
    assert!(due_again, "a refresh is due again after the interval");
    assert!(
        !att.window_occluded(),
        "not occluded until the observer says so"
    );
    assert_eq!(
        att.min_present_duration_sec().to_bits(),
        0.0_f64.to_bits(),
        "no throttle until attach derives one"
    );
    assert_eq!(
        att.pacing_bits(),
        pack_pacing(&pacing),
        "the pacing the latches carried"
    );
    assert_eq!(att.backing_scale(), 2, "the scale the latches carried");
    assert!(att.hdr_active(), "the layer mode attach configured");
    assert!(att.hdr_enable_requested());
    assert_eq!(att.color_space(), ColorSpacePolicy::Accurate);
    assert_eq!(att.window(), 0, "no window until the main thread finds one");

    unregister(view);
}

#[test]
fn derived_state_is_per_record() {
    let view_a = test_address_block();
    let view_b = view_a + 0x1000;

    let a = register(view_a, view_a + 8, &latches(AttachFlags::empty(), 1, None));
    let b = register(view_b, view_b + 8, &latches(AttachFlags::empty(), 1, None));
    a.set_hdr_active(true);
    a.follow_window(view_a + 0xF00, true);
    a.set_headroom(2.5);
    a.set_last_logged_headroom(2.5);
    a.set_min_present_duration(1.0 / 120.0);
    a.set_backing_scale(2);
    a.set_pacing_bits(pack_pacing(&PresentPacing {
        vsync_requested: false,
        max_fps: 0,
        mode_hz: 0,
    }));

    assert!(!b.hdr_active());
    assert!(!b.window_occluded());
    assert_eq!(b.headroom().to_bits(), 1.0_f32.to_bits());
    assert!(b.last_logged_headroom().is_none());
    assert_eq!(b.min_present_duration_sec().to_bits(), 0.0_f64.to_bits());
    assert_eq!(b.backing_scale(), 1);
    assert_eq!(b.window(), 0);
    assert_eq!(
        b.pacing_bits(),
        pack_pacing(&PresentPacing {
            vsync_requested: true,
            max_fps: 60,
            mode_hz: 0,
        }),
    );
    assert!(a.hdr_active() && a.window_occluded());
    assert_eq!(a.headroom().to_bits(), 2.5_f32.to_bits());
    assert_eq!(
        a.last_logged_headroom().map(f32::to_bits),
        Some(2.5_f32.to_bits())
    );
    assert_eq!(
        a.min_present_duration_sec().to_bits(),
        (1.0_f64 / 120.0).to_bits()
    );
    assert_eq!(a.backing_scale(), 2);
    assert_eq!(a.window(), view_a + 0xF00);

    unregister(view_a);
    unregister(view_b);
}

#[test]
fn following_a_shown_window_clears_the_old_windows_occlusion() {
    let view = test_address_block();
    let (old, new) = (view + 0xA00, view + 0xB00);
    let att = register(view, view + 8, &latches(AttachFlags::empty(), 1, None));

    att.follow_window(old, false);
    att.set_window_occluded(true);
    assert!(
        att.window_occluded(),
        "the old window's observer covered it"
    );
    att.follow_window(new, false);
    assert_eq!(
        att.window(),
        new,
        "the record watches the window the view is in now"
    );
    assert!(
        !att.window_occluded(),
        "the shown window's state replaces the old window's"
    );

    unregister(view);
}

#[test]
fn following_into_no_window_clears_the_pointer_and_the_occlusion() {
    let view = test_address_block();
    let att = register(view, view + 8, &latches(AttachFlags::empty(), 1, None));

    att.follow_window(view + 0xA00, true);
    assert!(att.window_occluded());
    att.follow_window(0, false);
    assert_eq!(att.window(), 0, "no window to match notifications against");
    assert!(
        !att.window_occluded(),
        "a view in no window never suppresses a present"
    );

    unregister(view);
}

#[test]
fn geometry_streaks_are_independent() {
    let view_a = test_address_block();
    let view_b = view_a + 0x1000;

    let a = register(view_a, view_a + 8, &latches(AttachFlags::empty(), 1, None));
    let b = register(view_b, view_b + 8, &latches(AttachFlags::empty(), 1, None));
    let enlarged = PresentGeometry {
        src: (640, 480),
        dst: (1280, 960),
    };
    let mut settled = false;
    for _ in 0..30 {
        settled = a.present_settled(enlarged);
    }
    assert!(settled, "thirty presents at one geometry settle A");
    assert!(
        !b.present_settled(enlarged),
        "B's first present is its own count, not A's"
    );
    let other = PresentGeometry {
        src: (640, 480),
        dst: (1290, 970),
    };
    assert!(!a.present_settled(other), "a change on A restarts A");
    assert!(
        !b.present_settled(enlarged),
        "B is two presents in, untouched by A"
    );

    unregister(view_a);
    unregister(view_b);
}

#[test]
fn a_detached_record_publishes_nowhere() {
    let view = test_address_block();

    let sinks = (AtomicU32::new(0), AtomicU32::new(0));
    let att = register(
        view,
        view + 8,
        &latches(AttachFlags::empty(), 1, Some(&sinks)),
    );
    publish_backing_scale(&att, 2);
    assert_eq!(
        sinks.0.load(Ordering::Relaxed),
        2,
        "a live record publishes into its sink"
    );
    request_cursor_kick_all();
    assert_eq!(
        sinks.1.load(Ordering::Acquire),
        1,
        "a live record is kicked"
    );

    assert!(unregister(view).is_some());
    sinks.0.store(0, Ordering::Relaxed);
    sinks.1.store(0, Ordering::Relaxed);
    publish_backing_scale(&att, 3);
    assert_eq!(
        sinks.0.load(Ordering::Relaxed),
        0,
        "nothing is written after the teardown"
    );
    request_cursor_kick_all();
    assert_eq!(
        sinks.1.load(Ordering::Acquire),
        0,
        "nothing is kicked after the teardown"
    );
}

/// Screen sizes for a test publication: a panel of `width` by `height`, backed at twice that.
fn screen(width: u32, height: u32) -> ScreenSizes {
    ScreenSizes {
        panel: Some((width, height)),
        backing: Some((width * 2, height * 2)),
    }
}

#[test]
fn the_sink_holds_the_screen_sizes_remembered_last() {
    let view = test_address_block();
    let sink = AtomicU64::new(0);
    let att = register(
        view,
        view + 8,
        &AttachLatches {
            screen_sizes_sink: core::ptr::from_ref(&sink) as usize,
            ..latches(AttachFlags::empty(), 1, None)
        },
    );
    let (a, b) = (screen(1920, 1080), screen(2560, 1440));
    for order in [[&a, &b, &a], [&b, &a, &b]] {
        for sizes in order {
            publish_screen_sizes(&att, sizes);
            assert_eq!(sink.load(Ordering::Relaxed), sizes.pack());
            assert_eq!(
                att.screen_sizes_published.load(Ordering::Relaxed),
                sizes.pack(),
                "the remembered word is the one the sink holds"
            );
        }
    }

    assert!(unregister(view).is_some());
    let remembered = att.screen_sizes_published.load(Ordering::Relaxed);
    publish_screen_sizes(&att, &screen(1280, 800));
    assert_eq!(
        sink.load(Ordering::Relaxed),
        remembered,
        "nothing is written after the teardown"
    );
    assert_eq!(
        att.screen_sizes_published.load(Ordering::Relaxed),
        remembered,
        "a word that reached no sink is not remembered"
    );
}

#[test]
fn a_reregistered_view_address_is_a_new_record() {
    let view = test_address_block();

    let sinks = (AtomicU32::new(0), AtomicU32::new(0));
    let first = register(
        view,
        view + 8,
        &latches(AttachFlags::empty(), 1, Some(&sinks)),
    );
    assert!(unregister(view).is_some());
    let second = register(view, view + 8, &latches(AttachFlags::empty(), 1, None));
    assert!(!is_same(&first, &second), "the address names a new record");
    assert!(is_same(
        &find(view).expect("the new record is live"),
        &second
    ));
    // The old record's handle is stale even though its key is live again:
    // the guard compares records, not keys, so its sink is never written.
    publish_backing_scale(&first, 2);
    assert_eq!(
        sinks.0.load(Ordering::Relaxed),
        0,
        "the stale record publishes nowhere"
    );
    assert!(unregister(view).is_some());
    assert!(find(view).is_none());
}

#[test]
fn a_reset_makes_the_refresh_due_at_once() {
    let view = test_address_block();

    let att = register(view, view + 8, &latches(AttachFlags::empty(), 1, None));
    assert!(
        att.begin_headroom_refresh(),
        "the first present queues the attach-time refresh"
    );
    att.end_headroom_refresh();
    assert!(
        !att.begin_headroom_refresh(),
        "one present in, the next poll is an interval away"
    );
    assert!(
        att.request_refresh(),
        "a Reset with no refresh in flight queues one now"
    );
    att.end_headroom_refresh();
    assert!(
        !att.begin_headroom_refresh(),
        "the Reset's refresh was the one refresh; the interval restarted with it"
    );

    unregister(view);
}

#[test]
fn a_reset_during_a_refresh_in_flight_defers_to_the_next_present() {
    let view = test_address_block();

    let att = register(view, view + 8, &latches(AttachFlags::empty(), 1, None));
    assert!(att.begin_headroom_refresh(), "the poll queued a refresh");
    assert!(
        !att.request_refresh(),
        "the Reset finds it in flight and queues nothing"
    );
    att.end_headroom_refresh();
    assert!(
        att.begin_headroom_refresh(),
        "the next present queues another, which reads the pacing the Reset latched"
    );

    unregister(view);
}

#[test]
fn a_reset_repaces_one_record_only() {
    let view_a = test_address_block();
    let view_b = view_a + 0x1000;

    let a = register(view_a, view_a + 8, &latches(AttachFlags::empty(), 1, None));
    let b = register(view_b, view_b + 8, &latches(AttachFlags::empty(), 1, None));
    // Both records are past their attach-time refresh.
    assert!(a.begin_headroom_refresh());
    a.end_headroom_refresh();
    assert!(b.begin_headroom_refresh());
    b.end_headroom_refresh();

    let immediate = pack_pacing(&PresentPacing {
        vsync_requested: false,
        max_fps: 0,
        mode_hz: 0,
    });
    a.set_pacing_bits(immediate);
    assert!(a.request_refresh(), "A's Reset queues A's refresh");
    assert_eq!(a.pacing_bits(), immediate);
    assert_eq!(
        b.pacing_bits(),
        pack_pacing(&PresentPacing {
            vsync_requested: true,
            max_fps: 60,
            mode_hz: 0,
        }),
        "B keeps the pacing its own attach latched"
    );
    assert!(
        !b.begin_headroom_refresh(),
        "B's next present is not due: A's Reset left B's interval alone"
    );
    a.end_headroom_refresh();

    unregister(view_a);
    unregister(view_b);
}

/// Latches for a record on `hwnd` holding a reference on `client_surface`.
fn surface_latches(hwnd: u64, client_surface: usize) -> AttachLatches {
    AttachLatches {
        hwnd,
        client_surface,
        ..latches(AttachFlags::empty(), 1, None)
    }
}

#[test]
fn the_newest_live_record_on_the_window_names_the_surface() {
    let view_a = test_address_block();
    let view_b = view_a + 0x1000;
    let view_c = view_a + 0x2000;
    let view_other = view_a + 0x3000;
    let hwnd = u64::try_from(view_a + 0x40).expect("a test address fits a u64");

    let retained = |surface: usize| surface;
    assert_eq!(
        retain_newest_surface_on(hwnd, retained),
        NewestSurface::None,
        "no record yet"
    );

    let a = register(view_a, view_a + 8, &surface_latches(hwnd, 0xa000));
    std::thread::sleep(std::time::Duration::from_millis(2));
    let b = register(view_b, view_b + 8, &surface_latches(hwnd, 0xb000));
    std::thread::sleep(std::time::Duration::from_millis(2));
    register(view_c, view_c + 8, &surface_latches(hwnd, 0));
    let other = register(
        view_other,
        view_other + 8,
        &surface_latches(hwnd + 1, 0xd000),
    );
    for att in [&a, &b, &other] {
        att.note_frame_submitted();
    }
    assert_eq!(
        retain_newest_surface_on(hwnd, retained),
        NewestSurface::Retained(0xb000),
        "the newest record holding a surface, on this window only"
    );

    unregister(view_b);
    assert_eq!(
        retain_newest_surface_on(hwnd, retained),
        NewestSurface::Retained(0xa000),
        "an unregistered record names nothing"
    );
    assert_eq!(
        retain_newest_surface_on(hwnd, |_| 0),
        NewestSurface::None,
        "a surface the retain refuses is not handed back"
    );

    unregister(view_a);
    assert_eq!(
        retain_newest_surface_on(hwnd, retained),
        NewestSurface::None
    );
    unregister(view_c);
    unregister(view_other);
}

/// The newest record's surface is not retained before its device has submitted a frame.
///
/// An older record that has drawn does not stand in for it: the window shows
/// the newest device's surface, and that device presents it at its first
/// frame.
#[test]
fn a_newest_record_that_has_not_drawn_is_not_retained() {
    let view_a = test_address_block();
    let view_b = view_a + 0x1000;
    let hwnd = u64::try_from(view_a + 0x40).expect("a test address fits a u64");

    let a = register(view_a, view_a + 8, &surface_latches(hwnd, 0xa000));
    a.note_frame_submitted();
    std::thread::sleep(std::time::Duration::from_millis(2));
    let b = register(view_b, view_b + 8, &surface_latches(hwnd, 0xb000));
    assert!(!b.drew_frame(), "a new record has not drawn");

    let mut retains = 0;
    assert_eq!(
        retain_newest_surface_on(hwnd, |surface| {
            retains += 1;
            surface
        }),
        NewestSurface::NotDrawn(0xb000),
        "the newest record's surface waits for its device's first frame"
    );
    assert_eq!(
        retains, 0,
        "a surface that is not handed back takes no reference"
    );

    b.note_frame_submitted();
    assert_eq!(
        retain_newest_surface_on(hwnd, |surface| surface),
        NewestSurface::Retained(0xb000),
        "retained once its device has drawn"
    );

    unregister(view_a);
    unregister(view_b);
}

/// An unranked request reaches its own record, whatever the record's rank or surface.
#[test]
fn an_unranked_request_asks_for_its_own_record() {
    let view_a = test_address_block();
    let view_b = view_a + 0x1000;
    let view_c = view_a + 0x2000;
    let view_d = view_a + 0x3000;
    let hwnd = u64::try_from(view_a + 0x40).expect("a test address fits a u64");

    let sink_a = AtomicU64::new(0);
    let sink_b = AtomicU64::new(0);
    let sink_c = AtomicU64::new(0);
    register(view_a, view_a + 8, &request_latches(hwnd, 0xa000, &sink_a));
    std::thread::sleep(std::time::Duration::from_millis(2));
    register(view_b, view_b + 8, &request_latches(hwnd, 0xb000, &sink_b));
    register(view_c, view_c + 8, &request_latches(hwnd, 0, &sink_c));
    register(view_d, view_d + 8, &surface_latches(hwnd, 0xd000));

    let attached = ClientSurfaceRequest::ATTACHED;
    assert!(
        request_client_surface(view_a, attached, false, None),
        "a record a newer one outranks still asks"
    );
    assert!(request_client_surface(view_b, attached, false, None));
    assert!(
        request_client_surface(view_c, attached, false, None),
        "a record without a surface asks for itself"
    );
    assert!(
        !request_client_surface(view_d, attached, false, None),
        "a record without a request word asks nothing"
    );
    for sink in [&sink_a, &sink_b, &sink_c] {
        assert_eq!(sink.load(Ordering::Acquire), attached.pack(None));
    }

    unregister(view_a);
    assert!(
        !request_client_surface(view_a, attached, false, None),
        "an unregistered record asks nothing"
    );
    unregister(view_b);
    unregister(view_c);
    unregister(view_d);
}

/// The unshown pace releases one present per duration, counted from the schedule.
///
/// A frame ready before its slot waits for it, even when the presenter gets
/// to the frame late, so a late wake does not slow the pace; a frame ready
/// after its slot goes when it is ready, so a slow game does not burst.
#[test]
fn the_unshown_pace_releases_one_present_per_duration() {
    let pace = Duration::from_millis(16);
    let start = Instant::now();
    assert_eq!(
        next_unshown_release(None, start, pace),
        start,
        "the first present goes when it is ready"
    );
    assert_eq!(
        next_unshown_release(Some(start), start, pace),
        start + pace,
        "the next one a duration after the previous release"
    );
    assert_eq!(
        next_unshown_release(Some(start + pace), start + pace / 2, pace),
        start + pace * 2,
        "counted from the previous release, not from when the frame was ready"
    );
    let late = start + pace * 10;
    assert_eq!(
        next_unshown_release(Some(start), late, pace),
        late,
        "a frame ready after its slot goes when it is ready"
    );
}

/// Frames queued during a late wake keep one slot each on the schedule.
///
/// A background process has its timers coalesced, so the presenter reaches
/// frames well past their slots; the slot depends on when each frame was
/// ready and on the previous slot, never on when the presenter asks. Three
/// frames ready early get the next three slots, which are already past by
/// then, so they go at once and the average pace holds.
#[test]
fn frames_queued_during_a_late_wake_keep_their_slots() {
    let pace = Duration::from_millis(33);
    let start = Instant::now();
    let ready = start + pace / 2;
    let mut slot = start;
    for n in 1..=3 {
        slot = next_unshown_release(Some(slot), ready, pace);
        assert_eq!(
            slot,
            start + pace * n,
            "frame {n} takes its slot on the schedule"
        );
    }
}

/// Each record keeps its own unshown pace, as the display paces each layer on its own.
#[test]
fn each_record_keeps_its_own_unshown_pace() {
    let view_a = test_address_block();
    let view_b = view_a + 0x1000;
    let a = register(view_a, view_a + 8, &latches(AttachFlags::empty(), 1, None));
    let b = register(view_b, view_b + 8, &latches(AttachFlags::empty(), 1, None));
    let pace = Duration::from_millis(16);
    let now = Instant::now() + Duration::from_secs(1);
    assert_eq!(a.unshown_release_at(now, pace), now);
    assert_eq!(
        a.unshown_release_at(now, pace),
        now + pace,
        "the record kept its release"
    );
    assert_eq!(
        b.unshown_release_at(now, pace),
        now,
        "the other record starts its own"
    );
    assert_eq!(a.unshown_release_at(now, pace), now + pace * 2);
    unregister(view_a);
    unregister(view_b);
}

/// The run of undisplayed paced presents changes the window's state only at its limit and its end.
#[test]
fn an_undisplayed_run_changes_the_state_at_the_limit_and_at_its_end() {
    assert_eq!(
        undisplayed_run_edge(0, false),
        None,
        "one undisplayed present"
    );
    assert_eq!(
        undisplayed_run_edge(UNDISPLAYED_PACED_LIMIT - 1, false),
        Some(true),
        "the present that completes the run"
    );
    assert_eq!(
        undisplayed_run_edge(UNDISPLAYED_PACED_LIMIT, false),
        None,
        "a run past the limit"
    );
    assert_eq!(
        undisplayed_run_edge(u32::MAX, false),
        None,
        "a run saturated at the top"
    );
    assert_eq!(
        undisplayed_run_edge(UNDISPLAYED_PACED_LIMIT - 1, true),
        None,
        "a displayed present ends a run short of the limit"
    );
    assert_eq!(
        undisplayed_run_edge(UNDISPLAYED_PACED_LIMIT, true),
        Some(false),
        "a displayed present ends a run that reached it"
    );
    assert_eq!(
        undisplayed_run_edge(0, true),
        None,
        "displayed after displayed"
    );
}

/// A record displays nothing after the limit of undisplayed paced presents, until one is displayed.
#[test]
fn a_record_displays_nothing_from_the_limit_until_a_displayed_present() {
    let view = test_address_block();
    let att = register(view, view + 8, &latches(AttachFlags::empty(), 1, None));
    for _ in 0..4 {
        assert_eq!(att.note_paced_present(false), None);
    }
    assert_eq!(
        att.note_paced_present(true),
        None,
        "a displayed present resets a short run"
    );
    for _ in 1..UNDISPLAYED_PACED_LIMIT {
        assert_eq!(att.note_paced_present(false), None);
        assert!(!att.displays_nothing(), "short of the limit");
    }
    assert_eq!(
        att.note_paced_present(false),
        Some(true),
        "the run reached the limit"
    );
    assert!(att.displays_nothing());
    assert_eq!(
        att.note_paced_present(false),
        None,
        "no second edge past it"
    );
    assert!(att.displays_nothing());
    assert_eq!(
        att.note_paced_present(true),
        Some(false),
        "the first displayed present"
    );
    assert!(!att.displays_nothing());
    unregister(view);
}

/// Latches for a record on `hwnd` holding `client_surface`, asking through `sink`.
fn request_latches(hwnd: u64, client_surface: usize, sink: &AtomicU64) -> AttachLatches {
    AttachLatches {
        client_surface_request_sink: core::ptr::from_ref(sink) as usize,
        screen_sizes_sink: 0,
        ..surface_latches(hwnd, client_surface)
    }
}

#[test]
fn only_the_newest_record_with_a_surface_asks_for_it_again() {
    let view_a = test_address_block();
    let view_b = view_a + 0x1000;
    let view_c = view_a + 0x2000;
    let hwnd = u64::try_from(view_a + 0x40).expect("a test address fits a u64");

    let sink_a = AtomicU64::new(0);
    let sink_b = AtomicU64::new(0);
    let sink_c = AtomicU64::new(0);
    register(view_a, view_a + 8, &request_latches(hwnd, 0xa000, &sink_a));
    assert!(
        request_client_surface(view_a, ClientSurfaceRequest::VIEW_HIDDEN, true, None),
        "the only device on the window asks"
    );
    assert!(
        request_client_surface(
            view_a,
            ClientSurfaceRequest::CLIENT_AREA_CHANGED,
            true,
            None
        ),
        "and asks again for another reason"
    );
    assert_eq!(
        sink_a.swap(0, Ordering::Acquire),
        (ClientSurfaceRequest::VIEW_HIDDEN | ClientSurfaceRequest::CLIENT_AREA_CHANGED).pack(None),
        "the reasons accumulate until the device takes them"
    );

    std::thread::sleep(std::time::Duration::from_millis(2));
    register(view_b, view_b + 8, &request_latches(hwnd, 0xb000, &sink_b));
    std::thread::sleep(std::time::Duration::from_millis(2));
    register(view_c, view_c + 8, &request_latches(hwnd, 0, &sink_c));
    assert!(
        !request_client_surface(view_a, ClientSurfaceRequest::VIEW_HIDDEN, true, None),
        "a device a newer one on its window outranks is hidden on purpose"
    );
    assert!(
        !request_client_surface(view_c, ClientSurfaceRequest::VIEW_HIDDEN, true, None),
        "a record without a surface has nothing to show"
    );
    assert!(request_client_surface(
        view_b,
        ClientSurfaceRequest::VIEW_HIDDEN,
        true,
        None
    ));
    assert_eq!(sink_a.load(Ordering::Acquire), 0);
    assert_eq!(sink_c.load(Ordering::Acquire), 0);
    assert_eq!(
        sink_b.swap(0, Ordering::Acquire),
        ClientSurfaceRequest::VIEW_HIDDEN.pack(None)
    );

    unregister(view_b);
    assert!(
        !request_client_surface(view_b, ClientSurfaceRequest::VIEW_HIDDEN, true, None),
        "an unregistered record asks nothing"
    );
    assert_eq!(sink_b.load(Ordering::Acquire), 0);
    assert!(
        request_client_surface(view_a, ClientSurfaceRequest::VIEW_HIDDEN, true, None),
        "the window's newest device again once the later one left"
    );

    unregister(view_a);
    unregister(view_c);
}

/// A resize replaces the pending size, with none for none; other requests leave it.
#[test]
fn a_resize_request_replaces_the_pending_size() {
    let view = test_address_block();
    let hwnd = u64::try_from(view + 0x40).expect("a test address fits a u64");
    let sink = AtomicU64::new(0);
    register(view, view + 8, &request_latches(hwnd, 0, &sink));

    let resized = ClientSurfaceRequest::CLIENT_AREA_CHANGED;
    assert!(request_client_surface(
        view,
        ClientSurfaceRequest::ATTACHED,
        false,
        None
    ));
    assert!(request_client_surface(
        view,
        resized,
        false,
        Some((800, 600))
    ));
    assert!(request_client_surface(
        view,
        resized,
        false,
        Some((1024, 768))
    ));
    assert_eq!(
        ClientSurfaceRequest::unpack(sink.load(Ordering::Acquire)),
        (ClientSurfaceRequest::ATTACHED | resized, Some((1024, 768))),
    );
    assert!(request_client_surface(
        view,
        ClientSurfaceRequest::VIEW_HIDDEN,
        false,
        None
    ));
    assert_eq!(
        ClientSurfaceRequest::unpack(sink.load(Ordering::Acquire)).1,
        Some((1024, 768)),
        "a request for another reason keeps the pending resize's size"
    );
    assert!(request_client_surface(view, resized, false, None));
    assert_eq!(
        ClientSurfaceRequest::unpack(sink.load(Ordering::Acquire)),
        (
            ClientSurfaceRequest::ATTACHED | ClientSurfaceRequest::VIEW_HIDDEN | resized,
            None
        ),
        "a view that collapsed drops the size it had"
    );
    unregister(view);
}

#[test]
fn a_record_without_a_request_word_asks_nothing() {
    let view = test_address_block();
    let hwnd = u64::try_from(view + 0x40).expect("a test address fits a u64");

    register(view, view + 8, &surface_latches(hwnd, 0xf000));
    assert!(!request_client_surface(
        view,
        ClientSurfaceRequest::VIEW_HIDDEN,
        true,
        None
    ));
    unregister(view);
}

/// The Reset path writes the rate and the main thread the display's rate, each its own half.
#[test]
fn the_clock_rate_and_the_display_rate_are_written_apart() {
    let view = test_address_block();
    let att = register(view, view + 8, &latches(AttachFlags::empty(), 1, None));
    assert_eq!(att.present_clock(), None, "a new record has no clock");
    assert!(
        att.set_display_rate(120_000_000),
        "the display's rate moved"
    );
    assert!(!att.set_display_rate(120_000_000), "and stays");
    assert_eq!(att.present_clock(), None, "a display rate is no clock");
    att.set_clock_rate(PAL_CLOCK.rate_micro_hz);
    assert_eq!(att.present_clock(), Some(PAL_CLOCK));
    assert!(att.set_display_rate(59_940_060));
    assert_eq!(
        att.present_clock(),
        Some(PresentClock {
            display_micro_hz: 59_940_060,
            ..PAL_CLOCK
        }),
        "the rate stays"
    );
    att.set_clock_rate(0);
    assert_eq!(att.present_clock(), None, "a Reset off the clock");
    att.set_clock_rate(PAL_CLOCK.rate_micro_hz);
    assert_eq!(
        att.present_clock().map(|clock| clock.display_micro_hz),
        Some(59_940_060),
        "the display's rate outlived the clock"
    );
    unregister(view);
}

/// Tick `k` of a schedule that started at `start`, computed as the schedule does.
fn tick(start: Instant, clock: PresentClock, k: u32) -> Instant {
    start + Duration::from_secs_f64(f64::from(k) * clock.period_secs())
}

#[test]
fn the_first_clocked_frame_goes_when_it_is_ready_and_starts_the_schedule() {
    let start = Instant::now();
    let mut schedule = None;
    assert_eq!(next_clock_tick(&mut schedule, PAL_CLOCK, start), start);
    assert_eq!(
        next_clock_tick(&mut schedule, PAL_CLOCK, start),
        tick(start, PAL_CLOCK, 1),
        "a frame ready at once waits for the next tick"
    );
    assert_eq!(
        next_clock_tick(&mut schedule, PAL_CLOCK, start + Duration::from_millis(30)),
        tick(start, PAL_CLOCK, 2),
        "a frame ready between two ticks takes the later one"
    );
}

#[test]
fn the_ticks_do_not_drift_at_59_94_hz() {
    let start = Instant::now();
    let mut schedule = None;
    next_clock_tick(&mut schedule, NTSC_CLOCK, start);
    let period = NTSC_CLOCK.period_secs();
    let ready = start + Duration::from_secs_f64((10_000_000.0 - 0.5) * period);
    let at = next_clock_tick(&mut schedule, NTSC_CLOCK, ready);
    // 10^7 periods of 1 / 59.940060 Hz, in whole nanoseconds.
    let exact = Duration::from_nanos(166_833_333_166_500);
    assert!(
        (at - start).abs_diff(exact) <= Duration::from_micros(1),
        "tick 10^7 lands {:?} from start, {exact:?} exact",
        at - start
    );
    let next = next_clock_tick(&mut schedule, NTSC_CLOCK, ready);
    assert!(
        (next - at).abs_diff(Duration::from_secs_f64(period)) <= Duration::from_micros(1),
        "the tick after it is one period later"
    );
}

#[test]
fn a_late_frame_takes_the_first_tick_at_or_after_it_was_ready() {
    let start = Instant::now();
    let mut schedule = None;
    next_clock_tick(&mut schedule, PAL_CLOCK, start);
    let late = start + Duration::from_millis(50);
    assert_eq!(
        next_clock_tick(&mut schedule, PAL_CLOCK, late),
        tick(start, PAL_CLOCK, 3),
        "ticks 1 and 2 passed before the frame was ready"
    );
    assert_eq!(
        next_clock_tick(&mut schedule, PAL_CLOCK, late),
        tick(start, PAL_CLOCK, 4),
        "the schedule did not shift to the late frame"
    );
}

#[test]
fn a_new_rate_restarts_the_schedule_and_a_new_display_does_not() {
    let start = Instant::now();
    let mut schedule = None;
    next_clock_tick(&mut schedule, PAL_CLOCK, start);
    next_clock_tick(&mut schedule, PAL_CLOCK, start);
    let ready = start + Duration::from_millis(7);
    assert_eq!(
        next_clock_tick(&mut schedule, NTSC_CLOCK, ready),
        ready,
        "the new rate counts from the frame that brought it"
    );
    assert_eq!(
        next_clock_tick(&mut schedule, NTSC_CLOCK, ready),
        tick(ready, NTSC_CLOCK, 1)
    );
    let other_display = PresentClock {
        display_micro_hz: 60_000_000,
        ..NTSC_CLOCK
    };
    assert_eq!(
        next_clock_tick(&mut schedule, other_display, ready),
        tick(ready, NTSC_CLOCK, 2),
        "a window moved to another display keeps its ticks"
    );
}

#[test]
fn an_index_about_to_overflow_restarts_the_schedule() {
    let start = Instant::now();
    let mut schedule = Some(ClockSchedule {
        rate_micro_hz: PAL_CLOCK.rate_micro_hz,
        start,
        last: u32::MAX - 1,
        free_at: None,
    });
    let ready = start + Duration::from_millis(1);
    assert_eq!(next_clock_tick(&mut schedule, PAL_CLOCK, ready), ready);
    assert_eq!(
        next_clock_tick(&mut schedule, PAL_CLOCK, ready),
        tick(ready, PAL_CLOCK, 1)
    );
}

#[test]
fn each_record_keeps_its_own_clock_schedule() {
    let view_a = test_address_block();
    let view_b = view_a + 0x1000;
    let a = register(view_a, view_a + 8, &latches(AttachFlags::empty(), 1, None));
    let b = register(view_b, view_b + 8, &latches(AttachFlags::empty(), 1, None));
    let now = Instant::now() + Duration::from_secs(1);
    assert_eq!(a.clock_tick(PAL_CLOCK, now), now);
    assert_eq!(a.clock_tick(PAL_CLOCK, now), tick(now, PAL_CLOCK, 1));
    let later = now + Duration::from_millis(3);
    assert_eq!(
        b.clock_tick(PAL_CLOCK, later),
        later,
        "the other record starts its own schedule"
    );
    assert_eq!(a.clock_tick(PAL_CLOCK, now), tick(now, PAL_CLOCK, 2));
    unregister(view_a);
    unregister(view_b);
}

/// How many of `frames` ticks `tick_ns` apart find a refresh of a display `refresh_ns` apart.
///
/// Whole nanoseconds, so a tick that meets a refresh exactly meets it on every run.
fn frames_shown(tick_ns: u64, refresh_ns: u64, frames: u32) -> usize {
    let start = Instant::now();
    let refresh = Duration::from_nanos(refresh_ns);
    let mut free_at = None;
    (0..frames)
        .filter(|&k| {
            let tick = start + Duration::from_nanos(tick_ns * u64::from(k));
            takes_refresh(&mut free_at, tick, refresh)
        })
        .count()
}

#[test]
fn a_clock_that_outruns_the_display_drops_what_finds_no_refresh() {
    // The first frame also finds the refresh before its tick free: 301, 601.
    assert_eq!(
        frames_shown(8_333_333, 16_666_666, 600),
        301,
        "120 on 60: every other frame"
    );
    assert_eq!(
        frames_shown(6_944_444, 8_333_333, 720),
        601,
        "144 on 120: one frame in six dropped"
    );
    assert_eq!(
        frames_shown(16_666_667, 16_683_333, 1000),
        1000,
        "60 on 59.94: no drop in the first 16.7 s"
    );
    assert_eq!(
        frames_shown(16_666_667, 16_683_333, 2003),
        2002,
        "60 on 59.94: one drop in the next 16.7 s"
    );
}

#[test]
fn a_clock_the_display_keeps_up_with_drops_nothing() {
    assert_eq!(frames_shown(8_334_571, 8_333_333, 7200), 7200);
}

#[test]
fn a_pause_saves_up_one_refresh_at_most() {
    let start = Instant::now();
    let refresh = Duration::from_millis(10);
    let mut free_at = None;
    assert!(takes_refresh(&mut free_at, start, refresh));
    let after_pause = start + Duration::from_millis(100);
    assert!(takes_refresh(&mut free_at, after_pause, refresh));
    assert!(
        takes_refresh(
            &mut free_at,
            after_pause + Duration::from_millis(1),
            refresh
        ),
        "the refresh saved up during the pause"
    );
    assert!(!takes_refresh(
        &mut free_at,
        after_pause + Duration::from_millis(2),
        refresh
    ));
    assert!(takes_refresh(
        &mut free_at,
        after_pause + Duration::from_millis(10),
        refresh
    ));
}

#[test]
fn a_frame_a_period_late_gives_way_to_a_newer_one_only() {
    let tick = Instant::now();
    let period = Duration::from_millis(20);
    let gives_way_at =
        |late_ms, newer| gives_way(tick, tick + Duration::from_millis(late_ms), period, newer);
    assert!(gives_way_at(20, true));
    assert!(gives_way_at(45, true));
    assert!(!gives_way_at(19, true), "its successor's tick is not due");
    assert!(!gives_way_at(45, false), "nothing newer to show");
}

#[test]
fn a_restarted_schedule_frees_every_refresh() {
    let start = Instant::now();
    let mut schedule = None;
    next_clock_tick(&mut schedule, PAL_CLOCK, start);
    let current = schedule.as_mut().expect("started");
    let refresh = Duration::from_secs(1);
    let ms = |ms| start + Duration::from_millis(ms);
    assert!(takes_refresh(&mut current.free_at, ms(0), refresh));
    assert!(takes_refresh(&mut current.free_at, ms(1), refresh));
    assert!(!takes_refresh(&mut current.free_at, ms(2), refresh));
    next_clock_tick(&mut schedule, NTSC_CLOCK, start);
    let current = schedule.as_mut().expect("restarted");
    assert!(takes_refresh(&mut current.free_at, ms(2), refresh));
}

/// A record with no schedule yet books no refresh and refuses none.
#[test]
fn a_record_without_a_schedule_takes_every_refresh() {
    let view = test_address_block();
    let att = register(view, view + 8, &latches(AttachFlags::empty(), 1, None));
    let now = Instant::now();
    let refresh = Duration::from_millis(10);
    assert!(att.take_refresh(now, refresh));
    assert!(att.take_refresh(now, refresh), "nothing was booked");
    att.clock_tick(PAL_CLOCK, now);
    assert!(att.take_refresh(now, refresh));
    assert!(
        att.take_refresh(now, refresh),
        "the refresh before the tick"
    );
    assert!(!att.take_refresh(now, refresh), "the schedule booked both");
    unregister(view);
}
