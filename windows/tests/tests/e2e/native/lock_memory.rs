//! `mtld3d_set_lock_memory_source`: the memory `Lock` returns comes from the host's source.
//!
//! Each test names a source over a window it reserved before the first
//! `Direct3DCreate9`, which only a process of its own can do, so each runs in
//! a child process. Every call the layer makes asks for a power of two of
//! 16 MiB or more, aligned to its length. A source that answers null makes a
//! create that needs new memory fail with `E_OUTOFMEMORY`.

use mtld3d_tests::{Harness, IndexBuffer, VertexBuffer, os};
use mtld3d_types::{
    D3D_OK, D3DERR_INVALIDCALL, D3DFMT_A8R8G8B8, D3DFMT_INDEX16, D3DLOCK_DISCARD, D3DPOOL_DEFAULT,
    D3DPOOL_MANAGED, D3DUSAGE_DYNAMIC, D3DUSAGE_WRITEONLY, E_OUTOFMEMORY,
};

use super::in_plain_child;

/// The window a test reserves, far more than its creates need.
const WINDOW: usize = 4 << 30;

/// What the burst may reserve beyond the buffers alive at once.
///
/// The last refill is rounded up to 16 MiB, and how the sizes pack into
/// the blocks varies.
const BURST_SLACK: usize = 128 << 20;
/// The least a call of the layer asks for.
const MIN_RESERVE: usize = 16 << 20;
/// The length of the buffers locked here.
const BUFFER_LEN: u32 = 4096;

/// The `Lock` pointers of managed and renamed dynamic resources lie in the window.
///
/// A managed texture, a managed vertex buffer and two `DISCARD` locks of a
/// dynamic one. A source named after the first `Direct3DCreate9` is refused,
/// and so is a second one.
#[test]
fn lock_pointers_come_from_the_hosts_source() {
    in_plain_child("native-lock-memory-source", || {
        let (window, hr) = os::LockWindow::install(WINDOW);
        assert_eq!(hr, D3D_OK, "mtld3d_set_lock_memory_source");
        let h = Harness::new();
        assert_eq!(
            os::LockWindow::install(MIN_RESERVE).1,
            D3DERR_INVALIDCALL,
            "a second source, after Direct3DCreate9"
        );

        let tex = h.create_texture(256, 256, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
        let locked = tex.lock_rect(0, 0);
        let len = usize::try_from(locked.pitch()).expect("a pitch is positive") * 256;
        assert!(
            window.contains(locked.bits_ptr(), len),
            "the managed texture's Lock pointer lies in the window"
        );
        drop(locked);

        let vb = h.create_vertex_buffer(BUFFER_LEN, 0, 0, D3DPOOL_MANAGED);
        let lock = vb.lock(0, 0, 0);
        assert!(
            window.contains(lock.mapped(), BUFFER_LEN as usize),
            "the managed vertex buffer's Lock pointer lies in the window"
        );
        assert_eq!(lock.unlock(), D3D_OK, "Unlock");

        let dynamic = h.create_vertex_buffer(
            BUFFER_LEN,
            D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
            0,
            D3DPOOL_DEFAULT,
        );
        for _ in 0..2 {
            let lock = dynamic.lock(0, 0, D3DLOCK_DISCARD);
            assert!(
                window.contains(lock.mapped(), BUFFER_LEN as usize),
                "the dynamic vertex buffer's DISCARD Lock pointer lies in the window"
            );
            assert_eq!(lock.unlock(), D3D_OK, "Unlock");
        }

        window.with_reserves(|calls| {
            assert!(!calls.is_empty(), "the layer called the source");
            for call in calls {
                assert!(
                    call.len == call.align
                        && call.len.is_power_of_two()
                        && call.len >= MIN_RESERVE
                        && call.base != 0,
                    "a served call of {} bytes aligned to {}",
                    call.len,
                    call.align
                );
            }
        });
    });
}

/// The host's source serves the buffers alive, not their upload copies or released ones.
///
/// Four frames create 23,000 managed vertex and index buffers of a city
/// builder's sizes, write each once, and drop 10,000 of them again. What the
/// source is asked for has to stay within what the system-memory copies of
/// the buffers alive at once take, with [`BURST_SLACK`] on top.
#[test]
fn a_buffer_burst_reserves_what_its_live_buffers_take() {
    in_plain_child("native-lock-memory-burst", || {
        let (window, hr) = os::LockWindow::install(WINDOW);
        assert_eq!(hr, D3D_OK, "mtld3d_set_lock_memory_source");
        let h = Harness::new();
        let taken = burst_of_managed_buffers(&h);
        let reserved = window.reserved_bytes();
        assert!(
            reserved <= taken + BURST_SLACK,
            "the source was asked for {} MiB, and the buffers take {} MiB at once",
            reserved >> 20,
            taken >> 20
        );
    });
}

/// Create, write and drop the burst's buffers; the most their backings take at once, in bytes.
fn burst_of_managed_buffers(h: &Harness) -> usize {
    /// Vertex buffer sizes, each with its cumulative share per mille.
    const VERTEX_SIZES: [(u32, u32); 6] = [
        (304, 180),
        (446, 2_500),
        (753, 8_800),
        (961, 33_000),
        (990, 175_000),
        (1000, 960_000),
    ];
    /// Index buffer sizes, each with its cumulative share per mille.
    const INDEX_SIZES: [(u32, u32); 5] = [
        (499, 180),
        (818, 2_500),
        (983, 8_800),
        (996, 33_000),
        (1000, 175_000),
    ];
    /// Buffers of each kind a frame creates, and how many older ones it drops first.
    const FRAMES: [(usize, usize); 4] = [(2750, 0), (2750, 0), (3000, 2500), (3000, 2500)];
    let bytes = vec![0x5Au8; 960_000];
    let mut roll = rolls();
    let mut vertices: Vec<(VertexBuffer<'_>, usize)> = Vec::new();
    let mut indices: Vec<(IndexBuffer<'_>, usize)> = Vec::new();
    let (mut taken, mut most) = (0, 0);
    for (create, release) in FRAMES {
        for _ in 0..release {
            taken -= vertices.swap_remove(roll() % vertices.len()).1;
            taken -= indices.swap_remove(roll() % indices.len()).1;
        }
        for _ in 0..create {
            let len = pick(&VERTEX_SIZES, roll() % 1000);
            let buffer = h.create_vertex_buffer(len, 0, 0, D3DPOOL_MANAGED);
            buffer.lock(0, 0, 0).write(&bytes[..len as usize]);
            vertices.push((buffer, taken_by(len as usize)));
            taken += taken_by(len as usize);
            let len = pick(&INDEX_SIZES, roll() % 1000);
            let buffer = h.create_index_buffer(len, 0, D3DFMT_INDEX16, D3DPOOL_MANAGED);
            buffer.lock(0, 0, 0).write(&bytes[..len as usize]);
            indices.push((buffer, taken_by(len as usize)));
            taken += taken_by(len as usize);
        }
        most = most.max(taken);
        assert_eq!(h.present(), D3D_OK, "Present");
    }
    most
}

/// A fixed sequence of numbers below 2^24.
fn rolls() -> impl FnMut() -> usize {
    let mut state = 0x1234_5678u32;
    move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as usize
    }
}

/// The size of the first entry whose cumulative share per mille is above `roll`.
fn pick(sizes: &[(u32, u32)], roll: usize) -> u32 {
    sizes
        .iter()
        .find(|(share, _)| roll < *share as usize)
        .expect("the shares end at 1000")
        .1
}

/// What the allocator takes for `len` bytes: 16 KiB pages, powers of two above 64 KiB.
const fn taken_by(len: usize) -> usize {
    let padded = len.next_multiple_of(16 << 10);
    if padded > 64 << 10 {
        padded.next_power_of_two()
    } else {
        padded
    }
}

/// A create that needs memory the source refuses answers `E_OUTOFMEMORY`.
///
/// The same create succeeds once the source serves again.
#[test]
fn a_refused_reserve_fails_the_create_with_out_of_memory() {
    in_plain_child("native-lock-memory-refused", || {
        let (window, hr) = os::LockWindow::install(WINDOW);
        assert_eq!(hr, D3D_OK, "mtld3d_set_lock_memory_source");
        let h = Harness::new();
        // 128 MiB for level 0, more than any block the source served so far.
        let create = || h.try_create_texture(4096, 8192, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
        window.refuse(true);
        let (hr, tex) = create();
        assert_eq!(
            (hr, tex.is_null()),
            (E_OUTOFMEMORY, true),
            "CreateTexture with the source refusing"
        );
        assert!(
            window.with_reserves(|calls| calls.iter().any(|call| call.base == 0)),
            "the layer asked the source and was refused"
        );
        window.refuse(false);
        let (hr, tex) = create();
        assert_eq!(
            (hr, tex.is_null()),
            (D3D_OK, false),
            "CreateTexture with the source serving again"
        );
        drop(mtld3d_tests::Texture::from_raw(tex));
    });
}
