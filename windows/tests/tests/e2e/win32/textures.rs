//! The texture tests that read or write a level through `GetDC`, or measure the address space.

use mtld3d_tests::{Harness, MemorySample, Texture, assert_pixel_eq, os::SurfaceDcGdi};
use mtld3d_types::{
    D3DERR_INVALIDCALL, D3DFMT_A8R8G8B8, D3DFMT_R5G6B5, D3DFMT_X1R5G5B5, D3DFMT_X8R8G8B8,
    D3DLOCK_READONLY, D3DPOOL_DEFAULT, D3DPOOL_MANAGED,
};

use crate::{
    device::{run_in_private_log_child, running_as},
    textures::{draws_bracketing, release_uploaded_staging, sample_at, sample_center},
};

/// Textures released and created again in one frame take no more address space than before.
///
/// The set is five times what the page-box pool parks of texture staging, so
/// most of what a release gives up waits for a later `Present` to free it.
/// None follows here: each round releases every texture and creates as many
/// of the same size, and those have to take the waiting pages' place. The
/// figures are those of the whole process, so a child that runs nothing else
/// takes them.
#[test]
fn textures_replaced_within_one_frame_take_no_more_address_space() {
    const CHILD: &str = "replaced-textures-memory.exe";
    const SIDE: u32 = 512;
    const RED: u32 = 0xFFFF_0000;
    // One MiB each, five times the 32 MiB staging share of the default pool.
    const TEXTURES: usize = 160;
    const ROUNDS: usize = 4;
    const LIMIT: u64 = 16 << 20;
    if !running_as(CHILD) {
        run_in_private_log_child(CHILD, "warn");
        return;
    }

    let h = Harness::new();
    let load = || -> Vec<Texture<'_>> {
        (0..TEXTURES)
            .map(|_| h.create_texture(SIDE, SIDE, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED))
            .collect()
    };
    let texels = vec![RED; (SIDE * SIDE) as usize];
    let mut textures = load();
    for texture in &textures {
        texture.lock_rect(0, 0).write_u32(&texels);
        let sampled = sample_center(&h, texture).to_pixel();
        assert_pixel_eq(sampled, RED, "an uploaded texture");
    }
    let before = MemorySample::now();
    for round in 0..ROUNDS {
        drop(textures);
        textures = load();
        let after = MemorySample::now();
        let committed = after.committed().saturating_sub(before.committed());
        let used = (after.committed() + after.reserved())
            .saturating_sub(before.committed() + before.reserved());
        assert!(
            committed < LIMIT && used < LIMIT,
            "round {round}: {committed} bytes more committed, {used} bytes more in use"
        );
    }
}

/// A `GetDC` on an `X1R5G5B5` level reads and writes it through the 5-5-5 DIB.
///
/// The DIB's `BI_BITFIELDS` masks cover the three colour channels only, so
/// the padding bit is outside anything GDI reads or writes and the level's
/// texels round-trip through it unchanged.
#[test]
fn get_dc_on_an_x1r5g5b5_level_round_trips_a_texel() {
    const GREEN555: u16 = 0x03E0;
    const RED555: u16 = 0x7C00;
    const GREEN_COLORREF: u32 = 0x0000_FF00;
    const RED_COLORREF: u32 = 0x0000_00FF;
    let h = Harness::new();
    let tex = h.create_texture(4, 4, 1, 0, D3DFMT_X1R5G5B5, D3DPOOL_MANAGED);
    tex.lock_rect(0, 0).write(&[GREEN555; 16]);

    let surface = tex.surface_level(0);
    let dc = surface.dc();
    assert_eq!(
        dc.get_pixel(3, 3),
        GREEN_COLORREF,
        "the DC reads the texels the lock wrote"
    );
    assert_eq!(
        dc.set_pixel(3, 3, RED_COLORREF),
        RED_COLORREF,
        "SetPixel stores full-scale channels exactly in a 5-5-5 DIB"
    );
    assert_eq!(dc.release(), 0, "ReleaseDC");

    {
        let locked = tex.lock_rect(0, D3DLOCK_READONLY);
        let pitch_px = locked.pitch().cast_unsigned() as usize / 2;
        let texels = locked.as_u16(pitch_px * 4);
        assert_eq!(
            texels[pitch_px * 3 + 3] & 0x7FFF,
            RED555,
            "what GDI drew reached the level's staging"
        );
        assert_eq!(
            texels[0] & 0x7FFF,
            GREEN555,
            "the texels GDI left alone kept the lock's own pixels"
        );
    }

    // The quad spans the unit square over a 640x480 target, so texel (3, 3)
    // covers x 480..640, y 360..480 and texel (0, 0) covers x 0..160,
    // y 0..120.
    let drawn = sample_at(&h, &tex, 560, 420);
    assert!(
        drawn.r > 200 && drawn.g < 60,
        "a draw samples the texel GDI drew, got {drawn:?}"
    );
    let untouched = sample_at(&h, &tex, 80, 60);
    assert!(
        untouched.g > 200 && untouched.r < 60,
        "the texels GDI left alone still sample as the lock wrote them, got {untouched:?}"
    );
}

/// `GetDC` on a released default-pool level maps the level's own texels.
///
/// The draw uploads the level and the staging goes once that upload is
/// answered, so the pixels live on the GPU alone and the slot points at the one
/// page every released level shares. A DIB over that page reads whatever it
/// holds and its writes reach every other released level, so the DC reads the
/// level back first, the way a `LockRect` of it does.
#[test]
fn get_dc_on_a_released_default_pool_level_reads_the_level_back() {
    const SIZE: u32 = 64;
    const TEXELS: usize = (SIZE * SIZE) as usize;
    const GREEN: u32 = 0xFF00_FF00;
    const GREEN_COLORREF: u32 = 0x0000_FF00;
    const RED_COLORREF: u32 = 0x0000_00FF;
    let h = Harness::new();
    let tex = h.create_texture(SIZE, SIZE, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT);
    {
        let mut locked = tex.lock_rect(0, 0);
        locked.write_u32(&[GREEN; TEXELS]);
    }
    // The draw is what uploads the level.
    assert_pixel_eq(sample_center(&h, &tex).to_pixel(), GREEN, "upload");
    release_uploaded_staging(&h);

    let surface = tex.surface_level(0);
    let dc = surface.dc();
    let last = (SIZE - 1).cast_signed();
    for (x, y, name) in [(0, 0, "first texel"), (last, last, "last texel")] {
        assert_eq!(
            dc.get_pixel(x, y),
            GREEN_COLORREF,
            "the DC reads the {name}"
        );
    }
    assert_eq!(
        dc.set_pixel(0, 0, RED_COLORREF),
        RED_COLORREF,
        "SetPixel stores full-scale channels exactly in an 8-8-8-8 DIB",
    );
    assert_eq!(dc.release(), 0, "ReleaseDC");

    // The quad spans the unit square over a 640x480 target, so texel (0, 0)
    // covers x 0..10, y 0..7: read a point inside that band.
    let painted = sample_at(&h, &tex, 5, 3);
    assert!(
        painted.r > 200 && painted.g < 50 && painted.b < 50,
        "a draw samples the texel GDI painted, so it reached the GPU, got {painted:?}"
    );
    let untouched = sample_center(&h, &tex);
    assert!(
        untouched.r < 50 && untouched.g > 200 && untouched.b < 50,
        "the texels GDI left alone still sample as the lock wrote them, got {untouched:?}"
    );
}

/// A draw under a held `GetDC` leaves the level's staging where the DIB is.
///
/// The `UnlockRect` marks the level dirty, so the first draw after it uploads
/// the level and would release the staging the DC's DIB aliases: the DIB would
/// then read and write a page nothing owns, and GDI's drawing would reach the
/// texture nowhere. A held device context pins the level for its lifetime, so
/// the upload `ReleaseDC` schedules carries what GDI drew.
#[test]
fn a_draw_under_a_held_device_context_keeps_the_level_staging() {
    const SIZE: u32 = 64;
    const TEXELS: usize = (SIZE * SIZE) as usize;
    const GREEN: u32 = 0xFF00_FF00;
    const GREEN_COLORREF: u32 = 0x0000_FF00;
    const RED_COLORREF: u32 = 0x0000_00FF;
    let h = Harness::new();
    let tex = h.create_texture(SIZE, SIZE, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT);
    {
        let mut locked = tex.lock_rect(0, 0);
        locked.write_u32(&[GREEN; TEXELS]);
    }

    // Nothing has uploaded the level yet, so the DC maps the pages the lock
    // wrote rather than a re-materialised copy of them.
    let surface = tex.surface_level(0);
    let dc = surface.dc();
    assert_eq!(
        dc.get_pixel(0, 0),
        GREEN_COLORREF,
        "the DC reads the texels the lock wrote"
    );
    // Two draws while the DC is held: the first uploads the level and is the
    // one that would release its staging, the second retires the upload job
    // holding the only other reference to those pages.
    for pass in ["first draw under the DC", "second draw under the DC"] {
        assert_pixel_eq(sample_center(&h, &tex).to_pixel(), GREEN, pass);
    }
    assert_eq!(
        dc.set_pixel(0, 0, RED_COLORREF),
        RED_COLORREF,
        "SetPixel stores full-scale channels exactly in an 8-8-8-8 DIB",
    );
    assert_eq!(dc.release(), 0, "ReleaseDC");

    // The quad spans the unit square over a 640x480 target, so texel (0, 0)
    // covers x 0..10, y 0..7: read a point inside that band.
    let painted = sample_at(&h, &tex, 5, 3);
    assert!(
        painted.r > 200 && painted.g < 50 && painted.b < 50,
        "a draw samples the texel GDI painted through the held DC, got {painted:?}"
    );
    let untouched = sample_center(&h, &tex);
    assert!(
        untouched.r < 50 && untouched.g > 200 && untouched.b < 50,
        "the texels GDI left alone still sample as the lock wrote them, got {untouched:?}"
    );
}

/// A texture level is either mapped or holds a DC, never both.
///
/// A level's `LockRect` is recorded on the parent texture, so nothing about the
/// lock is visible on the surface shell itself; `GetDC` has to consult the
/// parent to see it. Each call succeeds once the other side has been given up.
#[test]
fn get_dc_and_lock_rect_on_a_texture_level_exclude_each_other() {
    const SIZE: u32 = 8;
    let sentinel = 0xdead_beef_usize as *mut core::ffi::c_void;
    let h = Harness::new();
    let tex = h.create_texture(SIZE, SIZE, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    let surface = tex.surface_level(0);

    {
        let _locked = surface.lock_rect(0);
        let (hr, out) = surface.get_dc(sentinel);
        assert_eq!(
            hr, D3DERR_INVALIDCALL,
            "GetDC while the level's LockRect is outstanding must return INVALIDCALL"
        );
        assert_eq!(
            out, sentinel,
            "a rejected GetDC must not write through the out HDC"
        );
    }
    let dc = surface.dc();

    let (hr, bits_null) = surface.lock_rect_probe(0);
    assert_eq!(
        hr, D3DERR_INVALIDCALL,
        "LockRect while the level's DC is open must return INVALIDCALL"
    );
    assert!(
        !bits_null,
        "a rejected LockRect must not write through the out D3DLOCKED_RECT"
    );
    assert_eq!(dc.release(), 0, "ReleaseDC");

    let (hr, bits_null) = surface.lock_rect_probe(0);
    assert_eq!(hr, 0, "the released DC leaves the level lockable again");
    assert!(!bits_null, "an accepted LockRect maps the level");
    assert_eq!(surface.unlock_rect(), 0, "UnlockRect");
}

/// `GetDC` on one level is rejected while another level of the texture is locked.
///
/// D3D9 gates `GetDC` on the whole resource: any outstanding map, on any
/// sub-resource, rejects it. Each level surface is its own shell, so the state
/// the call reads has to be the parent texture's rather than the shell's.
#[test]
fn get_dc_on_a_texture_level_is_rejected_while_another_level_is_locked() {
    const SIZE: u32 = 8;
    let sentinel = 0xdead_beef_usize as *mut core::ffi::c_void;
    let h = Harness::new();
    let tex = h.create_texture(SIZE, SIZE, 2, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    let level0 = tex.surface_level(0);

    {
        let _locked = tex.lock_rect(1, 0);
        let (hr, out) = level0.get_dc(sentinel);
        assert_eq!(
            hr, D3DERR_INVALIDCALL,
            "GetDC on level 0 while level 1 is locked must return INVALIDCALL"
        );
        assert_eq!(
            out, sentinel,
            "a rejected GetDC must not write through the out HDC"
        );
    }

    let dc = level0.dc();
    assert_eq!(
        dc.release(),
        0,
        "the released lock leaves the texture DC-able again"
    );
}

/// `IDirect3DTexture9::LockRect` is rejected while a level surface holds a DC.
///
/// The DC is taken through a level shell and blocks the whole resource, so both
/// the texture entry point and another level's surface have to see it. Every
/// level is lockable again once the DC is released.
#[test]
fn texture_lock_rect_is_rejected_while_a_level_holds_a_dc() {
    const SIZE: u32 = 8;
    const LEVELS: u32 = 2;
    let h = Harness::new();
    let tex = h.create_texture(SIZE, SIZE, LEVELS, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    let level0 = tex.surface_level(0);
    let level1 = tex.surface_level(1);
    let dc = level0.dc();

    for level in 0..LEVELS {
        let (hr, bits_null) = tex.lock_rect_probe(level, 0);
        assert_eq!(
            hr, D3DERR_INVALIDCALL,
            "LockRect({level}) while the texture holds a DC must return INVALIDCALL"
        );
        assert!(
            !bits_null,
            "a rejected LockRect must not write through the out D3DLOCKED_RECT"
        );
    }
    let (hr, _) = level1.lock_rect_probe(0);
    assert_eq!(
        hr, D3DERR_INVALIDCALL,
        "another level's surface LockRect must see the DC too"
    );

    assert_eq!(dc.release(), 0, "ReleaseDC");

    for level in 0..LEVELS {
        let (hr, bits_null) = tex.lock_rect_probe(level, 0);
        assert_eq!(hr, 0, "the released DC leaves level {level} lockable again");
        assert!(!bits_null, "an accepted LockRect maps the level");
        assert_eq!(tex.unlock_rect(level), 0, "UnlockRect({level})");
    }
}

#[test]
fn get_dc_on_an_odd_width_16_bit_texture_level_round_trips_a_texel() {
    // A row of an odd number of 2-byte texels is not a whole number of dwords,
    // and GDI steps a DIB by the row length rounded up to four bytes, rejecting
    // any pitch below that. A texture level's staging carries that same stride,
    // so the DIB aliases it directly; a level two bytes short of it would start
    // every row late and run the last one off the end of the allocation.
    const W: u32 = 33;
    const H: u32 = 4;
    const GREEN_565: u16 = 0x07E0;
    const RED_565: u16 = 0xF800;
    const GREEN_COLORREF: u32 = 0x0000_FF00;
    const RED_COLORREF: u32 = 0x0000_00FF;
    let h = Harness::new();
    let tex = h.create_texture(W, H, 1, 0, D3DFMT_R5G6B5, D3DPOOL_MANAGED);
    {
        let mut locked = tex.lock_rect(0, 0);
        let pitch = locked.pitch();
        assert_eq!(
            pitch,
            (W * 2).next_multiple_of(4).cast_signed(),
            "the level locks at the dword-rounded stride GDI derives for its DIB"
        );
        let pitch_px = pitch.cast_unsigned() / 2;
        let seed = vec![GREEN_565; (pitch_px * H) as usize];
        locked.write(&seed);
    }

    // The last texel of the last row is the one a DIB over the tighter staging
    // never reaches: its row starts two bytes late and runs off the end.
    let (last_x, last_y) = ((W - 1).cast_signed(), (H - 1).cast_signed());
    let surface = tex.surface_level(0);
    let dc = surface.dc();
    assert_eq!(
        dc.get_pixel(last_x, last_y),
        GREEN_COLORREF,
        "the DC reads the texels the lock wrote, last row included",
    );
    assert_eq!(
        dc.set_pixel(last_x, last_y, RED_COLORREF),
        RED_COLORREF,
        "SetPixel stores full-scale channels exactly in a 5-6-5 DIB",
    );
    assert_eq!(dc.release(), 0, "ReleaseDC");

    {
        let locked = tex.lock_rect(0, mtld3d_types::D3DLOCK_READONLY);
        let pitch_px = locked.pitch().cast_unsigned() as usize / 2;
        let texels = locked.as_u16(pitch_px * H as usize);
        assert_eq!(
            texels[pitch_px * (H as usize - 1) + W as usize - 1],
            RED_565,
            "what GDI drew into the last texel reached the level's staging",
        );
        assert_eq!(
            texels[0], GREEN_565,
            "the texels GDI left alone kept the lock's own pixels",
        );
    }

    // The quad spans the unit square over a 640x480 target, so texel (32, 3)
    // covers roughly x 621..640, y 360..480: read the middle of that band, well
    // clear of its edges.
    let last = sample_at(&h, &tex, 630, 420);
    assert!(
        last.r > 200 && last.g < 50 && last.b < 50,
        "a draw samples the last texel GDI drew, so the level reached the GPU, got {last:?}"
    );
    let untouched = sample_at(&h, &tex, 10, 60);
    assert!(
        untouched.r < 50 && untouched.g > 200 && untouched.b < 50,
        "the texels GDI left alone still sample as the lock wrote them, got {untouched:?}"
    );
}

/// `GetDC` drawing between two draws leaves the first draw its texels.
///
/// The level is locked before the frame and uploaded by the first draw; the
/// device context maps the same staging that upload still reads.
#[test]
fn intra_frame_get_dc_keeps_per_draw_content() {
    const RED: u32 = 0xFFFF_0000;
    const BLUE: u32 = 0xFF00_00FF;
    const BLUE_COLORREF: u32 = 0x00FF_0000;
    let h = Harness::new();
    let texture = h.create_texture(1, 1, 1, 0, D3DFMT_X8R8G8B8, D3DPOOL_MANAGED);
    texture.lock_rect(0, 0).write_u32(&[RED]);
    let level = texture.surface_level(0);
    let pixels = draws_bracketing(&h, &texture, |_| {
        let dc = level.dc();
        assert_eq!(dc.set_pixel(0, 0, BLUE_COLORREF), BLUE_COLORREF, "SetPixel");
        assert_eq!(dc.release(), 0, "ReleaseDC");
    });
    // GDI stores 0 in the X8 byte; the format samples alpha as one regardless.
    assert_eq!(pixels, [RED, BLUE], "draws bracketing a GetDC write");
}
