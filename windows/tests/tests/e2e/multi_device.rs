//! Several devices alive at once, each on its own window.
//!
//! The unix side keeps one attachment record per device, keyed by the metal
//! view attach created, and every present and every teardown addresses its
//! own. These tests drive two and three devices side by side through the
//! paths that look a record up: interleaved presents past the interval at
//! which the presenting thread asks the main thread for a display
//! reconciliation, a teardown beside a device that keeps presenting, and an
//! attach beside a device that is already live. The last two tests move the
//! devices onto two threads: one where each device's wait for its own frame
//! meets the other's submissions in the unix-side registry of in-flight
//! command buffers, and one where two devices under `render.scale` read back
//! at once, so each device's readback resolve has to run in a scratch texture
//! of its own.

use std::sync::{
    Barrier,
    atomic::{AtomicU32, Ordering},
};

use mtld3d_tests::{
    Harness, HarnessConfig, SharedDevice, SharedQuery, SharedTexture, Texture, VertexBuffer,
    VertexShader, assert_pixel_eq, spawn_scoped,
};
use mtld3d_types::{
    D3DCREATE_HARDWARE_VERTEXPROCESSING, D3DCREATE_MULTITHREADED, D3DERR_INVALIDCALL,
    D3DFMT_A8R8G8B8, D3DFMT_D24S8, D3DFMT_INDEX16, D3DFVF_XYZ, D3DGETDATA_FLUSH, D3DISSUE_BEGIN,
    D3DISSUE_END, D3DPOOL_DEFAULT, D3DPOOL_MANAGED, D3DPOOL_SYSTEMMEM,
    D3DPRESENT_INTERVAL_IMMEDIATE, D3DPT_TRIANGLELIST, D3DQUERYTYPE_EVENT, D3DQUERYTYPE_OCCLUSION,
    D3DSBT_ALL, D3DUSAGE_DYNAMIC, D3DVERTEXTEXTURESAMPLER0, Guid,
};

use super::{
    device::{
        PRIVATE_LOG_FILTER, await_logged_lines, logged_lines, run_in_private_log_child, running_as,
    },
    resource_misc::POSITION_DECL,
    shaders::{PS_COLOR_PASSTHROUGH, centered_triangle, vs_fetch_to_color},
    textures::sample_center,
};

/// Two devices attached at once present independently, and a teardown leaves the other alone.
///
/// Both devices present past the interval at which the presenting thread
/// queues a headroom refresh on the main thread, so that walk runs on each
/// device's own view while the other is live; each then reads back its own
/// colour. Releasing the first device retires its record while the second
/// keeps presenting, a third device attaches beside the live second, and the
/// two go away in the reverse order.
///
/// What this cannot detect: with a process-wide record in place of the
/// per-device one these devices still render their own frames, because the
/// harness windows are hidden, the headroom is 1.0 everywhere and a present
/// routes by its own layer. What it guards is the per-device lookup on every
/// present and detach path: a present that dereferences a retired record, a
/// detach that retires the wrong one, or a lock order that wedges between the
/// submit thread and the main thread's reconciliation ends this test rather
/// than passing it.
#[test]
fn two_live_devices_present_independently() {
    const PRESENTS: u32 = 40;
    const RED: u32 = 0xFFFF_0000;
    const GREEN: u32 = 0xFF00_FF00;
    const BLUE: u32 = 0xFF00_00FF;

    let first = Harness::new();
    let second = Harness::new();
    for _ in 0..PRESENTS {
        first.render_once(RED, |_| {});
        second.render_once(GREEN, |_| {});
    }
    assert_pixel_eq(
        first.read_pixel(1, 1),
        RED,
        "first device beside the second",
    );
    assert_pixel_eq(
        second.read_pixel(1, 1),
        GREEN,
        "second device beside the first",
    );

    // The window outlives the device it served.
    assert_eq!(
        first.release_device(),
        0,
        "the first device is fully released"
    );
    for _ in 0..PRESENTS {
        second.render_once(GREEN, |_| {});
    }
    assert_pixel_eq(
        second.read_pixel(1, 1),
        GREEN,
        "second device after the first was released",
    );

    let third = Harness::new();
    for _ in 0..PRESENTS {
        second.render_once(GREEN, |_| {});
        third.render_once(BLUE, |_| {});
    }
    assert_pixel_eq(
        second.read_pixel(1, 1),
        GREEN,
        "second device beside the third",
    );
    assert_pixel_eq(
        third.read_pixel(1, 1),
        BLUE,
        "third device attached beside the live second",
    );
    drop(third);
    drop(second);
}

/// Drive one device through `FRAMES` frames, each flushed through its occlusion query.
///
/// `GetData(D3DGETDATA_FLUSH)` parks on the unix-side wait for the frame the
/// `Present` before it submitted, so every frame of this loop is one wait
/// against the registry of in-flight command buffers.
fn present_and_flush(
    device: &SharedDevice<'_>,
    query: &SharedQuery<'_>,
    frames: u32,
) -> Vec<(&'static str, i32)> {
    let mut results = Vec::new();
    for _ in 0..frames {
        results.push(("Issue(BEGIN)", query.issue(D3DISSUE_BEGIN)));
        results.push(("Issue(END)", query.issue(D3DISSUE_END)));
        results.push(("Present", device.present()));
        results.push(("GetData(FLUSH)", query.data_u32(D3DGETDATA_FLUSH).0));
    }
    results
}

/// Two devices on two threads each wait for their own frames.
///
/// Each worker drives one `D3DCREATE_MULTITHREADED` device: it brackets an
/// empty frame with an occlusion query, presents, and flushes the query,
/// which waits for the frame it just submitted. The two devices mint the
/// same sequence numbers, so the unix-side registry of in-flight command
/// buffers has to tell them apart: a wait that lands on the other device's
/// buffer ends the process under the Metal validation layer when that buffer
/// is not yet committed, and without the layer a wait whose entry the other
/// device's completion removed retires a frame early. Both windows are
/// created, pumped and destroyed on this thread, so the workers never touch
/// a window. The collision is timing-dependent, so one run guards the lookup
/// rather than proving it.
#[test]
fn two_devices_on_two_threads_wait_for_their_own_frames() {
    const FRAMES: u32 = 300;
    const RED: u32 = 0xFFFF_0000;
    const GREEN: u32 = 0xFF00_FF00;

    // `IMMEDIATE`: a hidden window is held to the pace a vsync request sets,
    // and the collision wants the frames as dense as the threads make them.
    let config = HarnessConfig {
        behavior_flags: D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED,
        presentation_interval: D3DPRESENT_INTERVAL_IMMEDIATE,
        ..HarnessConfig::default()
    };
    let first = Harness::create(&config);
    let second = Harness::create(&config);
    let first_query = first
        .create_query(D3DQUERYTYPE_OCCLUSION)
        .expect("OCCLUSION query is supported");
    let second_query = second
        .create_query(D3DQUERYTYPE_OCCLUSION)
        .expect("OCCLUSION query is supported");
    let first_shared = first.shared();
    let second_shared = second.shared();
    let first_shared_query = first_shared.share_query(&first_query);
    let second_shared_query = second_shared.share_query(&second_query);
    let finished = AtomicU32::new(0);

    std::thread::scope(|scope| {
        let first_worker = spawn_scoped(scope, || {
            let results = present_and_flush(&first_shared, &first_shared_query, FRAMES);
            finished.fetch_add(1, Ordering::AcqRel);
            results
        });
        let second_worker = spawn_scoped(scope, || {
            let results = present_and_flush(&second_shared, &second_shared_query, FRAMES);
            finished.fetch_add(1, Ordering::AcqRel);
            results
        });
        while finished.load(Ordering::Acquire) < 2 {
            assert!(first.pump(), "WM_QUIT on the first window");
            assert!(second.pump(), "WM_QUIT on the second window");
            std::thread::yield_now();
        }
        for worker in [first_worker, second_worker] {
            let results = worker.join().expect("a worker thread panicked");
            // `GetData` may answer `S_FALSE` (1) for a query the GPU has not
            // retired; every other call answers `D3D_OK`, and no call fails.
            for (call, hr) in &results {
                assert!(*hr >= 0, "{call} on a worker thread failed: 0x{hr:08X}");
            }
        }
    });

    first.render_once(RED, |_| {});
    second.render_once(GREEN, |_| {});
    assert_pixel_eq(
        first.read_pixel(1, 1),
        RED,
        "first device after its thread stopped",
    );
    assert_pixel_eq(
        second.read_pixel(1, 1),
        GREEN,
        "second device after its thread stopped",
    );
}

/// What one worker's readbacks came to.
struct ReadbackOutcome {
    /// Readbacks that returned a colour other than the one cleared to.
    mismatches: u32,
    /// The first mismatch, as `(frame, pixel)`.
    first_wrong: Option<(u32, u32)>,
    /// The first failing call, by name, with its hr.
    failed: Option<(&'static str, i32)>,
}

/// Clear, present and read back the centre pixel `frames` times.
///
/// Stops at the first failing call; a wrong colour is counted and the loop
/// goes on, so the count says how often the collision landed.
fn readback_own_colour(device: &SharedDevice<'_>, colour: u32, frames: u32) -> ReadbackOutcome {
    let mut outcome = ReadbackOutcome {
        mismatches: 0,
        first_wrong: None,
        failed: None,
    };
    for frame in 0..frames {
        let hr = device.clear_target(colour);
        if hr < 0 {
            outcome.failed = Some(("Clear", hr));
            return outcome;
        }
        let hr = device.present();
        if hr < 0 {
            outcome.failed = Some(("Present", hr));
            return outcome;
        }
        match device.read_pixel(320, 240) {
            Ok(pixel) if pixel == colour => {}
            Ok(pixel) => {
                outcome.mismatches += 1;
                outcome.first_wrong.get_or_insert((frame, pixel));
            }
            Err(failed) => {
                outcome.failed = Some(failed);
                return outcome;
            }
        }
    }
    outcome
}

/// Two scaled devices on two threads each read back their own pixels.
///
/// Under `render.scale` a readback resolves the render-resolution back buffer
/// up to its reported size in a scratch texture, then blits the scratch into
/// the caller's memory, both on the device's own queue. Two devices at one
/// size and format asked for the scratch at once, and Metal orders command
/// buffers within a queue only, so the other device's resolve could land
/// between this device's resolve and its blit: each read the other's frame.
/// The scratch is keyed by the queue now, and this drives two devices of the
/// same geometry through the readback at once. The collision is
/// timing-dependent, so one run guards the keying rather than proving it.
#[test]
fn two_scaled_devices_on_two_threads_read_back_their_own_pixels() {
    const FRAMES: u32 = 300;
    const RED: u32 = 0xFFFF_0000;
    const GREEN: u32 = 0xFF00_FF00;

    // `IMMEDIATE` for dense frames, as in the test above.
    let config = HarnessConfig {
        behavior_flags: D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED,
        config_entries: "render.scale=0.5",
        presentation_interval: D3DPRESENT_INTERVAL_IMMEDIATE,
        ..HarnessConfig::default()
    };
    let first = Harness::create(&config);
    let second = Harness::create(&config);
    let first_shared = first.shared();
    let second_shared = second.shared();
    let finished = AtomicU32::new(0);

    std::thread::scope(|scope| {
        let first_worker = spawn_scoped(scope, || {
            let results = readback_own_colour(&first_shared, RED, FRAMES);
            finished.fetch_add(1, Ordering::AcqRel);
            results
        });
        let second_worker = spawn_scoped(scope, || {
            let results = readback_own_colour(&second_shared, GREEN, FRAMES);
            finished.fetch_add(1, Ordering::AcqRel);
            results
        });
        while finished.load(Ordering::Acquire) < 2 {
            assert!(first.pump(), "WM_QUIT on the first window");
            assert!(second.pump(), "WM_QUIT on the second window");
            std::thread::yield_now();
        }
        for (name, worker) in [("first", first_worker), ("second", second_worker)] {
            let outcome = worker.join().expect("a worker thread panicked");
            assert!(
                outcome.failed.is_none(),
                "{name} device: {} failed on its worker thread: 0x{:08X}",
                outcome.failed.map_or("", |(call, _)| call),
                outcome.failed.map_or(0, |(_, hr)| hr)
            );
            assert_eq!(
                outcome.mismatches,
                0,
                "{name} device read another device's pixels in {} of {FRAMES} readbacks, \
                 first at frame {} reading 0x{:08X}",
                outcome.mismatches,
                outcome.first_wrong.map_or(0, |(frame, _)| frame),
                outcome.first_wrong.map_or(0, |(_, pixel)| pixel)
            );
        }
    });
}

/// Draw the centred triangle coloured by what vertex texture slot 0 fetches from `texture`.
///
/// The texture is bound at the vertex slot alone, so nothing but that slot's
/// bind and the draw that follows can bring it to `h`'s device. Returns the
/// pixel at the triangle's centre.
fn vertex_fetched_colour(h: &Harness, texture: &Texture<'_>) -> u32 {
    const BLUE: u32 = 0xFF00_00FF;
    assert_eq!(
        h.set_texture(D3DVERTEXTEXTURESAMPLER0, texture),
        0,
        "bind vertex sampler 0"
    );
    let vs = h.create_vertex_shader(&vs_fetch_to_color());
    let ps = h.create_pixel_shader(&PS_COLOR_PASSTHROUGH);
    assert_eq!(h.set_vertex_shader(&vs), 0, "SetVertexShader");
    assert_eq!(h.set_pixel_shader(&ps), 0, "SetPixelShader");
    assert_eq!(h.set_fvf(D3DFVF_XYZ), 0, "SetFVF");
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &centered_triangle()),
            0,
            "draw"
        );
    });
    let pixel = h.read_pixel(320, 280);
    assert_eq!(h.clear_vertex_shader(), 0, "unbind VS");
    assert_eq!(h.clear_pixel_shader(), 0, "unbind PS");
    assert_eq!(
        h.clear_texture(D3DVERTEXTEXTURESAMPLER0),
        0,
        "unbind vertex sampler 0"
    );
    pixel
}

/// A texture another live device used is sampled through a vertex texture slot of this one.
///
/// A `D3DPOOL_MANAGED` texture follows the device it is used on. A fragment
/// stage moves it over in the draw's stage walk, and a vertex texture slot has
/// to as well: bound at the slot alone, the texture stayed attached to the
/// device it came from, its levels never uploaded here, and the fetch found no
/// storage behind its id on this device's encoder.
#[test]
fn a_texture_bound_only_at_a_vertex_slot_moves_to_the_device_that_samples_it() {
    const GREEN: u32 = 0xFF00_FF00;
    let first = Harness::new();
    let second = Harness::new();
    let texture = first.create_texture(2, 2, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    texture.lock_rect(0, 0).write_u32(&[GREEN; 4]);

    assert_eq!(
        vertex_fetched_colour(&first, &texture),
        GREEN,
        "the device that created the texture fetches it"
    );
    assert_eq!(
        vertex_fetched_colour(&second, &texture),
        GREEN,
        "the second device fetches the texture it took over through the vertex slot"
    );
    assert_eq!(
        vertex_fetched_colour(&first, &texture),
        GREEN,
        "and the first device fetches it again once it moves back"
    );
}

/// What a round of [`trade_textures`] draws with, and with whom it keeps step.
struct Trade<'a> {
    /// One device's textures and the other's; each round a device takes the half it did not have.
    halves: [&'a [SharedTexture<'a>]; 2],
    round: &'a Barrier,
}

/// Draw with every texture of one half, then of the other, `rounds` times over.
///
/// Both workers start a round together, on opposite halves, so each draw
/// takes a texture over from the device the other worker is drawing on. A
/// texture is unbound before the round ends: the other device takes it next.
/// Returns the first failing call, by name, with its hr; the rounds go on
/// after it, since the other worker waits for this one at each.
fn trade_textures(
    device: &SharedDevice<'_>,
    trade: &Trade<'_>,
    first_half: usize,
    rounds: usize,
) -> Option<(&'static str, i32)> {
    let mut failed = None;
    let mut check = |call: &'static str, hr: i32| {
        if hr < 0 {
            failed.get_or_insert((call, hr));
        }
    };
    let triangle = centered_triangle();
    for round in 0..rounds {
        trade.round.wait();
        check("BeginScene", device.begin_scene());
        for texture in trade.halves[(first_half + round) % 2] {
            check("SetTexture", device.set_texture(0, Some(texture)));
            check(
                "DrawPrimitiveUP",
                device.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &triangle),
            );
        }
        check("SetTexture(null)", device.set_texture(0, None));
        check("EndScene", device.end_scene());
        check("Present", device.present());
    }
    failed
}

/// Two multithreaded devices take managed textures from each other at once.
///
/// A texture's move gives back the reference it held on the device it leaves,
/// while the adopting device's API lock is held. Waiting there for the lock
/// of the device being left stops both threads for good as soon as they move
/// textures both ways, so the test runs in a child, whose time is bounded.
/// Each device's count has to come out even: a reference lost or kept in a
/// race shows once the textures are gone.
#[test]
fn two_devices_trade_managed_textures_both_ways_at_once() {
    const CHILD: &str = "managed-texture-trade.exe";
    const ROUNDS: usize = 300;
    const HALF: usize = 16;
    const GREEN: u32 = 0xFF00_FF00;
    if !running_as(CHILD) {
        run_in_private_log_child(CHILD, PRIVATE_LOG_FILTER);
        return;
    }

    // `IMMEDIATE` for dense frames, as in the tests above.
    let config = HarnessConfig {
        behavior_flags: D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED,
        presentation_interval: D3DPRESENT_INTERVAL_IMMEDIATE,
        ..HarnessConfig::default()
    };
    let first = Harness::create(&config);
    let second = Harness::create(&config);
    let alone = [first.device_refcount(), second.device_refcount()];
    let textures: Vec<Texture<'_>> = (0..2 * HALF)
        .map(|index| {
            let device = if index < HALF { &first } else { &second };
            let texture = device.create_texture(4, 4, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
            texture.lock_rect(0, 0).write_u32(&[GREEN; 16]);
            texture
        })
        .collect();
    for device in [&first, &second] {
        assert_eq!(device.set_fvf(D3DFVF_XYZ), 0, "SetFVF");
    }

    let first_shared = first.shared();
    let second_shared = second.shared();
    let shared: Vec<SharedTexture<'_>> = textures
        .iter()
        .map(|texture| first_shared.share_texture(texture))
        .collect();
    let round = Barrier::new(2);
    let trade = Trade {
        halves: shared.split_at(HALF).into(),
        round: &round,
    };
    let finished = AtomicU32::new(0);
    std::thread::scope(|scope| {
        let workers = [(&first_shared, 1), (&second_shared, 0)].map(|(device, first_half)| {
            let (trade, finished) = (&trade, &finished);
            spawn_scoped(scope, move || {
                let failed = trade_textures(device, trade, first_half, ROUNDS);
                finished.fetch_add(1, Ordering::AcqRel);
                failed
            })
        });
        while finished.load(Ordering::Acquire) < 2 {
            assert!(first.pump(), "WM_QUIT on the first window");
            assert!(second.pump(), "WM_QUIT on the second window");
            std::thread::yield_now();
        }
        for (name, worker) in ["first", "second"].into_iter().zip(workers) {
            let failed = worker.join().expect("a worker thread panicked");
            assert_eq!(failed, None, "{name} device: a call failed on its worker");
        }
    });

    let held = u32::try_from(HALF).expect("small");
    assert_eq!(
        [first.device_refcount(), second.device_refcount()],
        alone.map(|count| count + held),
        "each device holds the references of the half it drew with last"
    );
    for (texture, device) in textures.iter().zip([&first, &second].into_iter().cycle()) {
        assert_pixel_eq(
            sample_center(device, texture).to_pixel(),
            GREEN,
            "a traded texture kept its texels",
        );
        assert_eq!(device.clear_texture(0), 0, "unbind");
    }
    drop(shared);
    drop(textures);
    assert_eq!(
        [first.device_refcount(), second.device_refcount()],
        alone,
        "every reference was given back"
    );
    assert_eq!(first.release_device(), 0, "the first device is released");
    assert_eq!(second.release_device(), 0, "the second device is released");
}

/// A device only managed textures hold frees the Metal storage of those released or moved away.
///
/// Each device keeps its own Metal copy of a texture it drew with, and drops
/// the copy with a frame it hands to its encoder. The application presents no
/// more on a device it released, so that device has to send such a frame
/// itself: here for the textures the application releases, then for those the
/// next device takes over, while one texture still keeps the device alive.
#[test]
fn a_device_held_by_textures_frees_those_that_leave_it() {
    const CHILD: &str = "departed-texture-storage.exe";
    const DROPPED: &str = "left the encoder cache";
    const BATCH: usize = 16;
    const GREEN: u32 = 0xFF00_FF00;
    if !running_as(CHILD) {
        run_in_private_log_child(CHILD, "warn,mtld3d::unix=debug");
        return;
    }

    let first = Harness::new();
    let make = || {
        let texture = first.create_texture(4, 4, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
        texture.lock_rect(0, 0).write_u32(&[GREEN; 16]);
        assert_pixel_eq(
            sample_center(&first, &texture).to_pixel(),
            GREEN,
            "a texture on the device that made it",
        );
        texture
    };
    let released: Vec<Texture<'_>> = (0..BATCH).map(|_| make()).collect();
    let moved: Vec<Texture<'_>> = (0..BATCH).map(|_| make()).collect();
    let kept = make();
    assert_eq!(first.clear_texture(0), 0, "unbind on the first device");
    assert_eq!(
        first.release_device(),
        u32::try_from(2 * BATCH + 1).expect("small"),
        "each texture holds the device"
    );
    assert_eq!(logged_lines(DROPPED).len(), 0, "no texture left it yet");

    drop(released);
    assert_eq!(await_logged_lines(DROPPED, BATCH).len(), BATCH);

    let second = Harness::new();
    for texture in &moved {
        assert_pixel_eq(
            sample_center(&second, texture).to_pixel(),
            GREEN,
            "a texture on the device it moved to",
        );
    }
    assert_eq!(await_logged_lines(DROPPED, 2 * BATCH).len(), 2 * BATCH);
    assert_eq!(
        first.test_cooperative_level(),
        0,
        "the last texture still holds the first device"
    );
    assert_eq!(second.clear_texture(0), 0, "unbind on the second device");
    drop(kept);
    drop(moved);
    assert_eq!(second.release_device(), 0, "the second device is released");
    drop(second);
}

/// A device a managed texture still holds goes on presenting after its own last reference went.
///
/// Every child of a device holds one reference on it for as long as the
/// application holds the child, a `D3DPOOL_MANAGED` texture like any other,
/// so the device's `Release` leaves it alive and its pointer usable. The
/// order is a game's that recreates its device at another size on the same
/// window: a texture of each device is kept, a state block recording is left
/// open, the next device is made at once, and the older devices clear and
/// present beside it. A device torn down at its `Release` would submit those
/// frames through freed memory. Each texture then moves to the last device on
/// its first bind there and takes its reference along, which ends the device
/// it left, and the last device ends with its own `Release`.
#[test]
fn a_device_held_by_a_managed_texture_presents_beside_its_successors() {
    const PRESENTS: u32 = 4;
    const RED: u32 = 0xFFFF_0000;
    const GREEN: u32 = 0xFF00_FF00;
    const BLUE: u32 = 0xFF00_00FF;

    // A device of this size on `device_window`, or on a window of its own for 0.
    let create = |width, height, device_window| {
        Harness::create(&HarnessConfig {
            behavior_flags: D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED,
            width,
            height,
            device_window,
            ..HarnessConfig::default()
        })
    };
    let present_red = |device: &Harness, name: &str| {
        for _ in 0..PRESENTS {
            assert_eq!(device.clear_target(RED), 0, "{name}: Clear");
            assert_eq!(device.present(), 0, "{name}: Present");
        }
        assert_eq!(
            device.test_cooperative_level(),
            0,
            "{name}: TestCooperativeLevel"
        );
    };

    let first = create(800, 600, 0);
    let green = first.create_texture(4, 4, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    green.lock_rect(0, 0).write_u32(&[GREEN; 16]);
    assert_pixel_eq(
        sample_center(&first, &green).to_pixel(),
        GREEN,
        "the first device's texture on it",
    );
    assert_eq!(first.clear_texture(0), 0, "unbind on the first device");
    assert_eq!(first.begin_state_block(), 0, "BeginStateBlock");
    assert_eq!(
        first.begin_state_block(),
        D3DERR_INVALIDCALL,
        "BeginStateBlock inside a recording"
    );
    let first_left = first.release_device();

    let second = create(1280, 1024, first.hwnd());
    let blue = second.create_texture(4, 4, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    blue.lock_rect(0, 0).write_u32(&[BLUE; 16]);
    assert_pixel_eq(
        sample_center(&second, &blue).to_pixel(),
        BLUE,
        "the second device's texture on it",
    );
    assert_eq!(second.clear_texture(0), 0, "unbind on the second device");
    present_red(&first, "first device beside the second");
    let second_left = second.release_device();

    let third = create(1280, 982, first.hwnd());
    present_red(&first, "first device beside the third");
    present_red(&second, "second device beside the third");
    assert_eq!(
        (first_left, second_left),
        (1, 1),
        "each released device is held by its managed texture"
    );

    let alone = third.device_refcount();
    assert_pixel_eq(
        sample_center(&third, &green).to_pixel(),
        GREEN,
        "the first device's texture on the third",
    );
    assert_pixel_eq(
        sample_center(&third, &blue).to_pixel(),
        BLUE,
        "the second device's texture on the third",
    );
    assert_eq!(third.clear_texture(0), 0, "unbind on the third device");
    assert_eq!(
        third.device_refcount(),
        alone + 2,
        "each texture took its device reference along"
    );
    drop(green);
    drop(blue);
    assert_eq!(
        third.device_refcount(),
        alone,
        "each texture gave its reference back"
    );
    present_red(&third, "third device alone");
    assert_eq!(third.release_device(), 0, "the third device is released");
    drop(third);
    drop(second);
}

/// Store private data on `buffer` until the layer's heap has reused what a dead device freed.
///
/// Private data is a copy the layer keeps in its own heap, of a size and a
/// content the application chooses. This stores each of
/// [`overwriting_blocks`], every byte 0xFF: a pointer read from a reused
/// block then faults at once, where it would otherwise still find what the
/// dead device left there.
pub fn overwrite_freed_device_memory(buffer: &VertexBuffer<'_>) {
    for (guid, len) in overwriting_blocks() {
        assert_eq!(
            buffer.set_private_data_hr(&guid, &vec![0xFF_u8; len]),
            0,
            "SetPrivateData"
        );
    }
}

/// The private data [`overwrite_freed_device_memory`] stores: the key and the length of each.
///
/// 32 copies in each size class a device can fall into.
pub fn overwriting_blocks() -> impl Iterator<Item = (Guid, usize)> {
    const COPIES: u32 = 32;
    (12..18_u16).flat_map(|exponent| {
        (4..8_u16).flat_map(move |quarters| {
            (0..COPIES).map(move |copy| {
                let guid = Guid {
                    data1: copy,
                    data2: exponent,
                    data3: quarters,
                    data4: [0; 8],
                };
                (guid, (1_usize << exponent) / 4 * usize::from(quarters))
            })
        })
    })
}

/// A multithreaded device on `device_window`, or on a window of its own for 0.
pub fn multithreaded_device(width: u32, height: u32, device_window: usize) -> Harness {
    Harness::create(&HarnessConfig {
        behavior_flags: D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED,
        width,
        height,
        depth_format: Some(D3DFMT_D24S8),
        device_window,
        ..HarnessConfig::default()
    })
}

/// Make objects on a new device, then release the device to zero over the references they hold.
///
/// The objects outlive the device, not the harness that owns the window, so
/// the harness is leaked.
pub fn released_to_zero<T>(make: impl FnOnce(&'static Harness) -> T) -> (&'static Harness, T) {
    let h: &'static Harness = Box::leak(Box::new(multithreaded_device(800, 600, 0)));
    let objects = make(h);
    let mut left = h.release_device();
    assert_ne!(left, 0, "the objects hold their device");
    while left != 0 {
        // SAFETY: gives back a reference one of the objects holds, as the
        // application under test does.
        left = unsafe { h.release_device_ref(h.device()) };
    }
    (h, objects)
}

/// Release `make`'s objects after their device was released to zero and another took its window.
///
/// An application that recreates its device can release the old one until the
/// count reaches zero while it still holds objects of it, and release those
/// later. The device's memory may hold anything by then, the successor
/// included, so an object that still follows its pointer to the device gives
/// its reference back on the successor or calls and frees through whatever is
/// there; [`overwrite_freed_device_memory`] makes that a fault.
/// The successor's count is compared around the releases, and it has to go on
/// presenting its own frames.
fn release_after_a_forced_device_release<T>(make: impl FnOnce(&'static Harness) -> T) {
    const PRESENTS: u32 = 8;
    const GREEN: u32 = 0xFF00_FF00;
    let (first, objects) = released_to_zero(make);
    let second = multithreaded_device(1280, 960, first.hwnd());
    let buffer = second.create_vertex_buffer(64, 0, D3DFVF_XYZ, D3DPOOL_DEFAULT);
    overwrite_freed_device_memory(&buffer);
    let alone = second.device_refcount();
    second.render_once(GREEN, |_| {});
    drop(objects);
    assert_eq!(
        second.device_refcount(),
        alone,
        "an object of the first device gave its reference back on the second"
    );
    for _ in 0..PRESENTS {
        second.render_once(GREEN, |_| {});
    }
    assert_pixel_eq(second.read_pixel(1, 1), GREEN, "the second device");
    assert_eq!(second.test_cooperative_level(), 0, "TestCooperativeLevel");
    drop(buffer);
    assert_eq!(second.release_device(), 0, "the second device is released");
}

#[test]
fn buffers_outlive_a_device_released_to_zero() {
    release_after_a_forced_device_release(|h| {
        [D3DPOOL_DEFAULT, D3DPOOL_MANAGED].map(|pool| {
            (
                h.create_vertex_buffer(4096, 0, D3DFVF_XYZ, pool),
                h.create_index_buffer(4096, 0, D3DFMT_INDEX16, pool),
            )
        })
    });
}

#[test]
fn shaders_and_declarations_outlive_a_device_released_to_zero() {
    release_after_a_forced_device_release(|h| {
        (
            h.create_vertex_shader(&vs_fetch_to_color()),
            h.create_pixel_shader(&PS_COLOR_PASSTHROUGH),
            h.create_vertex_declaration(&POSITION_DECL),
        )
    });
}

#[test]
fn standalone_surfaces_outlive_a_device_released_to_zero() {
    release_after_a_forced_device_release(|h| {
        (
            h.create_render_target(64, 64, D3DFMT_A8R8G8B8),
            h.create_depth_stencil_surface(64, 64, D3DFMT_D24S8),
            h.create_offscreen_plain_surface(64, 64, D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM),
        )
    });
}

#[test]
fn queries_and_state_blocks_outlive_a_device_released_to_zero() {
    release_after_a_forced_device_release(|h| {
        (
            h.create_query(D3DQUERYTYPE_EVENT).expect("an event query"),
            h.create_query(D3DQUERYTYPE_OCCLUSION)
                .expect("an occlusion query"),
            h.create_state_block(D3DSBT_ALL),
        )
    });
}

#[test]
fn implicit_surfaces_outlive_a_device_released_to_zero() {
    release_after_a_forced_device_release(|h| {
        (
            h.back_buffer(0),
            h.depth_stencil_surface()
                .expect("the implicit depth surface"),
        )
    });
}

#[test]
fn swap_chains_outlive_a_device_released_to_zero() {
    release_after_a_forced_device_release(|h| (h.implicit_swapchain(), h.additional_swapchain()));
}

/// The surface alone reads the device: its texture, which holds the device reference, is detached.
#[test]
fn a_default_pool_plain_surface_outlives_a_device_released_to_zero() {
    release_after_a_forced_device_release(|h| {
        h.create_offscreen_plain_surface(64, 64, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT)
    });
}

/// A plain surface released while the device lives takes no other object's hold on it along.
#[test]
fn a_buffer_outlives_its_device_after_a_plain_surface_was_released() {
    release_after_a_forced_device_release(|h| {
        let buffer = h.create_vertex_buffer(4096, 0, D3DFVF_XYZ, D3DPOOL_DEFAULT);
        drop(h.create_offscreen_plain_surface(64, 64, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT));
        buffer
    });
}

/// A dynamic buffer, whose own memory the GPU read in place.
#[test]
fn a_dynamic_buffer_outlives_a_device_released_to_zero() {
    release_after_a_forced_device_release(|h| {
        h.create_vertex_buffer(4096, D3DUSAGE_DYNAMIC, D3DFVF_XYZ, D3DPOOL_DEFAULT)
    });
}

/// A buffer released with its `Lock` still open.
#[test]
fn a_locked_buffer_outlives_a_device_released_to_zero() {
    release_after_a_forced_device_release(|h| {
        let buffer = h.create_vertex_buffer(4096, 0, D3DFVF_XYZ, D3DPOOL_MANAGED);
        core::mem::forget(buffer.lock(0, 0, 0));
        buffer
    });
}

/// `Capture` and `Apply` refuse a device that ended, and the block releases what it captured.
///
/// The block holds the last reference on the buffer it captured from stream
/// 0. An `Apply` that still bound the buffer would leave the binding as the
/// one reference to it, on a device that goes with the block.
#[test]
fn a_state_block_is_refused_once_its_device_was_released_to_zero() {
    let (_, block) = released_to_zero(|h| {
        let buffer = h.create_vertex_buffer(4096, 0, D3DFVF_XYZ, D3DPOOL_DEFAULT);
        assert_eq!(h.set_stream_source(0, &buffer, 0, 12), 0, "SetStreamSource");
        h.create_state_block(D3DSBT_ALL)
    });
    let (applied, captured) = (block.apply(), block.capture());
    drop(block);
    assert_eq!(applied, D3DERR_INVALIDCALL, "Apply");
    assert_eq!(captured, D3DERR_INVALIDCALL, "Capture");
}

/// A held swap chain hands out the back buffer the application holds, not a second object.
#[test]
fn a_held_swap_chain_names_the_held_back_buffer_after_its_device_ended() {
    let (_, (chain, held)) = released_to_zero(|h| (h.implicit_swapchain(), h.back_buffer(0)));
    let again = chain.back_buffer();
    assert_eq!(again.as_ptr(), held.as_ptr(), "one object per back buffer");
}

/// A back buffer first asked for after the device ended goes with the last object of the device.
///
/// A device made for this stands in for the application's object the surface
/// keeps as private data: its count shows the reference the surface holds
/// until it is freed.
#[test]
fn a_back_buffer_asked_for_after_the_end_is_freed_with_the_device() {
    let other = Harness::new();
    let alone = other.device_refcount();
    let (_, chain) = released_to_zero(Harness::implicit_swapchain);
    let back_buffer = chain.back_buffer();
    let guid = Guid {
        data1: 0x1468_0001,
        data2: 0,
        data3: 0,
        data4: [0; 8],
    };
    // SAFETY: `other`'s device outlives the surface.
    let hr = unsafe { back_buffer.set_private_data_unknown(&guid, other.device()) };
    assert_eq!(hr, 0, "SetPrivateData(D3DSPD_IUNKNOWN)");
    assert_eq!(
        other.device_refcount(),
        alone + 1,
        "the surface's reference"
    );
    drop(back_buffer);
    drop(chain);
    assert_eq!(other.device_refcount(), alone, "the surface is freed");
}

/// A texture made through the pointer of an ended device outlives that device's memory.
#[test]
fn a_texture_made_on_an_ended_device_outlives_it() {
    let (first, held) =
        released_to_zero(|h| h.create_vertex_buffer(4096, 0, D3DFVF_XYZ, D3DPOOL_DEFAULT));
    let second = multithreaded_device(1280, 960, first.hwnd());
    let buffer = second.create_vertex_buffer(64, 0, D3DFVF_XYZ, D3DPOOL_DEFAULT);
    let texture = first.create_texture(64, 64, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    drop(held);
    overwrite_freed_device_memory(&buffer);
    drop(texture);
    drop(buffer);
    assert_eq!(second.release_device(), 0, "the second device is released");
}

/// The log names a forced end with what is held, textures among it, and stays quiet otherwise.
///
/// The surface goes last on the first device: its texture's reference is the
/// device's last one, so the device ends inside the surface's own release.
/// The second device ends over a texture, which it detaches rather than
/// staying for it.
#[test]
fn only_a_forced_device_end_is_named_in_the_log() {
    const CHILD: &str = "device-ends.exe";
    const HELD: &str = "released the device to zero and still holds";
    if !running_as(CHILD) {
        run_in_private_log_child(CHILD, "warn,mtld3d::d3d9=info");
        return;
    }

    let h = Harness::new();
    let surface = h.create_offscreen_plain_surface(64, 64, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT);
    assert_eq!(h.release_device(), 1, "the surface holds the device");
    drop(surface);
    let (_, texture) =
        released_to_zero(|h| h.create_texture(64, 64, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT));
    let lines = await_logged_lines(HELD, 1);
    assert_eq!(lines.len(), 1, "the forced end alone: {lines:?}");
    assert!(
        lines[0].contains("holds 0 of its objects and 1 of its textures"),
        "{lines:?}"
    );
    drop(texture);
}

/// Each way an application can lose track of its references leaves a line of its own in the log.
///
/// A release of an object the device still binds, the end of a device whose
/// objects are still held, and a call on or a release of the ended device
/// all corrupt or crash an application much later, where nothing names the
/// call that began it.
#[test]
fn references_released_too_often_are_named_in_the_log() {
    const CHILD: &str = "released-too-often.exe";
    const OBJECT: &str = "more often than it had references";
    const HELD: &str = "released the device to zero and still holds 1 of its objects and 0 of";
    const CALLED: &str = "called a device it had released to zero";
    const RELEASED: &str = "released a device again that it had released to zero";
    if !running_as(CHILD) {
        run_in_private_log_child(CHILD, "warn,mtld3d::d3d9=info");
        return;
    }

    let h: &'static Harness = Box::leak(Box::new(Harness::new()));
    let shader = h.create_vertex_shader(&vs_fetch_to_color());
    assert_eq!(h.set_vertex_shader(&shader), 0, "SetVertexShader");
    let bound = shader.as_ptr();
    drop(shader);
    assert_eq!(logged_lines(OBJECT).len(), 0, "nothing released too often");
    drop(VertexShader::from_raw(bound));
    assert_eq!(await_logged_lines(OBJECT, 1).len(), 1);
    assert_eq!(h.clear_vertex_shader(), 0, "SetVertexShader(NULL)");

    let buffer = h.create_vertex_buffer(64, 0, D3DFVF_XYZ, D3DPOOL_DEFAULT);
    assert_eq!(h.release_device(), 1, "the buffer holds the device");
    // SAFETY: gives back the reference the buffer holds, as the application
    // under test does.
    assert_eq!(unsafe { h.release_device_ref(h.device()) }, 0);
    assert_eq!(await_logged_lines(HELD, 1).len(), 1);
    drop(buffer);
    for needle in [CALLED, RELEASED] {
        assert_eq!(logged_lines(needle).len(), 0, "the device is not used yet");
    }
    assert_eq!(h.device_refcount(), 0, "AddRef and Release of the device");
    for needle in [CALLED, RELEASED] {
        assert_eq!(await_logged_lines(needle, 1).len(), 1);
    }
}
