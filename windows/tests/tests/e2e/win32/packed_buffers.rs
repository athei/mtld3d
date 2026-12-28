//! The CPU copies of small buffers in the Win32 heap they share.

use mtld3d_tests::{Harness, VertexBuffer};
use mtld3d_types::{D3D_OK, D3DPOOL_MANAGED};

/// Small managed buffers share pages, 64-byte aligned, and keep what was written to each.
///
/// 256 buffers of 600 to 4,095 bytes hold about 640 KB. At 16 KiB each their
/// `Lock` pointers would lie in 256 different pages; packed they fit in half
/// of that, also with the holes that other tests of the process left in the
/// heap. Every other one is then released and created again, so
/// freed blocks are used a second time next to live ones.
#[test]
fn small_managed_buffers_share_pages() {
    let h = Harness::new();
    let mut buffers: Vec<(VertexBuffer<'_>, usize)> =
        (0..256).map(|index| create(&h, index)).collect();
    check(&buffers);
    for index in (0..256).step_by(2) {
        buffers[index as usize] = create(&h, index);
    }
    check(&buffers);
}

/// A program that writes just outside its buffers damages neither another buffer nor the heap.
///
/// 64 bytes on each side of every buffer are the layer's room for that.
#[test]
fn writes_just_outside_a_small_buffer_are_harmless() {
    write_outside_then_reuse(OUTSIDE);
}

/// A write that reaches the block address the heap keeps ahead of that room costs the block only.
///
/// The address is then no longer one the heap can have stored for the
/// buffer, so its memory is not freed and nothing reads through it.
#[test]
fn an_overwritten_block_address_is_not_freed() {
    write_outside_then_reuse(OUTSIDE + size_of::<usize>());
}

/// The room on each side of a packed buffer.
const OUTSIDE: usize = 64;

/// Fill `ahead` bytes ahead of 256 buffers and [`OUTSIDE`] behind them, then replace them all.
///
/// The bytes written read as an address that is a multiple of 16 in memory
/// nothing maps, in the upper half of a 32-bit process's space: a heap that
/// frees it faults, where it would refuse an unaligned one unread.
fn write_outside_then_reuse(ahead: usize) {
    const STRAY: u8 = 0x90;
    let h = Harness::new();
    let buffers: Vec<(VertexBuffer<'_>, usize)> = (0..256).map(|index| create(&h, index)).collect();
    for (buffer, len) in &buffers {
        let lock = buffer.lock(0, 0, 0);
        let before = lock.mapped().wrapping_sub(ahead);
        let behind = lock.mapped().wrapping_add(*len);
        // SAFETY: the layer keeps 64 bytes and a block address ahead of a packed
        // buffer in the buffer's own block, and `ahead` is at most that.
        unsafe { before.write_bytes(STRAY, ahead) };
        // SAFETY: 64 bytes behind the buffer are in its block too.
        unsafe { behind.write_bytes(STRAY, OUTSIDE) };
        assert_eq!(lock.unlock(), D3D_OK, "Unlock");
    }
    check(&buffers);
    drop(buffers);
    let again: Vec<(VertexBuffer<'_>, usize)> = (0..256).map(|index| create(&h, index)).collect();
    check(&again);
}

/// A managed buffer of 600 to 4,095 bytes filled with its own byte, and its length.
fn create(h: &Harness, index: u32) -> (VertexBuffer<'_>, usize) {
    let len = 600 + index * 389 % 3_496;
    let buffer = h.create_vertex_buffer(len, 0, 0, D3DPOOL_MANAGED);
    buffer.lock(0, 0, 0).write(&vec![fill(index); len as usize]);
    (buffer, len as usize)
}

/// The byte a buffer is filled with.
fn fill(index: u32) -> u8 {
    u8::try_from(index % 251).expect("below 251")
}

/// Check the contents, alignment and pages of every buffer.
fn check(buffers: &[(VertexBuffer<'_>, usize)]) {
    let mut pages = Vec::new();
    for (index, (buffer, len)) in (0..).zip(buffers) {
        let lock = buffer.lock(0, 0, 0);
        let bits = lock.mapped();
        assert!(bits.addr().is_multiple_of(64), "buffer {index} at {bits:p}");
        // SAFETY: the open lock maps the whole buffer, `len` bytes written at its creation.
        let bytes = unsafe { core::slice::from_raw_parts(bits, *len) };
        assert!(
            bytes.iter().all(|&byte| byte == fill(index)),
            "buffer {index} kept its bytes"
        );
        pages.push(bits.addr() >> 14);
        assert_eq!(lock.unlock(), D3D_OK, "Unlock");
    }
    pages.sort_unstable();
    pages.dedup();
    assert!(
        pages.len() <= 128,
        "{} buffers lie in {} pages of 16 KiB",
        buffers.len(),
        pages.len()
    );
}
