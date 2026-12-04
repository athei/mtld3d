//! `mtld3d_set_lock_memory_source`: the memory `Lock` returns comes from the host's source.
//!
//! Each test names a source over a window it reserved before the first
//! `Direct3DCreate9`, which only a process of its own can do, so each runs in
//! a child process. Every call the layer makes asks for a power of two of
//! 16 MiB or more, aligned to its length. A source that answers null makes a
//! create that needs new memory fail with `E_OUTOFMEMORY`.

use mtld3d_tests::{Harness, os};
use mtld3d_types::{
    D3D_OK, D3DERR_INVALIDCALL, D3DFMT_A8R8G8B8, D3DLOCK_DISCARD, D3DPOOL_DEFAULT, D3DPOOL_MANAGED,
    D3DUSAGE_DYNAMIC, D3DUSAGE_WRITEONLY, E_OUTOFMEMORY,
};

use super::in_plain_child;

/// The window a test reserves, far more than its creates need.
const WINDOW: usize = 4 << 30;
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
