//! Vertex/index buffers and buffer-backed draws (`DrawPrimitive` / `DrawIndexedPrimitive`).
//!
//! Plus the stream/index getter round-trip. Streams beyond stream 0 and
//! `SetStreamSourceFreq` are exercised in `streams.rs`.

use std::collections::BTreeMap;

use mtld3d_tests::{Harness, IndexBuffer, Vertex, VertexBuffer};
use mtld3d_types::{
    D3D_OK, D3DCULL_NONE, D3DERR_INVALIDCALL, D3DFMT_INDEX16, D3DFMT_INDEX32, D3DFVF_DIFFUSE,
    D3DFVF_XYZ, D3DLOCK_DISCARD, D3DLOCK_NOOVERWRITE, D3DLOCK_READONLY, D3DPOOL_DEFAULT,
    D3DPOOL_MANAGED, D3DPT_TRIANGLELIST, D3DRS_CULLMODE, D3DRS_LIGHTING, D3DRTYPE_INDEXBUFFER,
    D3DRTYPE_VERTEXBUFFER, D3DUSAGE_DYNAMIC, D3DUSAGE_WRITEONLY,
};

use super::device::{
    await_logged_lines, buffer_burst_turn, run_in_private_log_child, run_in_private_log_child_with,
    running_as,
};

const FVF: u32 = D3DFVF_XYZ | D3DFVF_DIFFUSE;
const BLUE: u32 = 0xFF00_00FF;
const MAGENTA: u32 = 0xFFFF_00FF;
const GREEN: u32 = 0xFF00_FF00;
const RED: u32 = 0xFFFF_0000;
const YELLOW: u32 = 0xFFFF_FF00;
/// Presents after a rename, so the draw that read the replaced pages retires.
///
/// The read-back before them waits for the frame of the rename, and the frames
/// after it give the encoder the turns it takes to retire what that frame
/// queued and the PE side the turns it takes to drop what the encoder let go.
const RETIRE_PRESENTS: usize = 3;
/// `PageBox`'s page, the unit the page-box pool sorts parked boxes by.
const PAGE_BYTES: u32 = 16 * 1024;
/// Pages of the vertex buffer whose pointer must outlive a rename under it.
///
/// No other e2e buffer pads to this many pages, so its class in the
/// page-box pool holds only the pages this test's renames park.
const RENAMED_VB_PAGES: u32 = 37;
/// Pages of the index buffer whose pointer must outlive a rename under it.
///
/// A pool class no other e2e buffer uses either.
const RENAMED_IB_PAGES: u32 = 41;

fn stride() -> u32 {
    u32::try_from(size_of::<Vertex>()).expect("vertex stride fits u32")
}

const fn solid_triangle(color: u32) -> [Vertex; 3] {
    [
        Vertex {
            x: 0.0,
            y: 0.5,
            z: 0.5,
            color,
        },
        Vertex {
            x: 0.5,
            y: -0.5,
            z: 0.5,
            color,
        },
        Vertex {
            x: -0.5,
            y: -0.5,
            z: 0.5,
            color,
        },
    ]
}

/// Drive the fixed-function pipeline so a draw shows the vertex diffuse colour.
fn arm_diffuse(h: &Harness) {
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.clear_texture(0), 0, "no texture");
    h.select_diffuse_stage(0);
    assert_eq!(h.set_fvf(FVF), 0, "SetFVF");
}

#[test]
fn draw_primitive_from_vertex_buffer() {
    let h = Harness::new();
    let tri = solid_triangle(GREEN);
    let vb = h.create_vertex_buffer(stride() * 3, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    vb.lock(0, 0, 0).write(&tri);

    arm_diffuse(&h);
    assert_eq!(
        h.set_stream_source(0, &vb, 0, stride()),
        0,
        "SetStreamSource"
    );
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_primitive(D3DPT_TRIANGLELIST, 0, 1),
            0,
            "DrawPrimitive"
        );
    });
    assert_eq!(h.read_pixel(320, 280), GREEN, "VB triangle renders green");
}

#[test]
fn draw_indexed_primitive_from_buffers() {
    let h = Harness::new();
    // A quad as four corners + two triangles of indices.
    let verts = [
        Vertex {
            x: -0.5,
            y: 0.5,
            z: 0.5,
            color: MAGENTA,
        },
        Vertex {
            x: 0.5,
            y: 0.5,
            z: 0.5,
            color: MAGENTA,
        },
        Vertex {
            x: -0.5,
            y: -0.5,
            z: 0.5,
            color: MAGENTA,
        },
        Vertex {
            x: 0.5,
            y: -0.5,
            z: 0.5,
            color: MAGENTA,
        },
    ];
    let indices: [u16; 6] = [0, 1, 2, 1, 3, 2];

    let vb = h.create_vertex_buffer(stride() * 4, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    vb.lock(0, 0, 0).write(&verts);
    let ib = h.create_index_buffer(12, D3DUSAGE_WRITEONLY, D3DFMT_INDEX16, D3DPOOL_DEFAULT);
    ib.lock(0, 0, 0).write(&indices);

    arm_diffuse(&h);
    assert_eq!(
        h.set_stream_source(0, &vb, 0, stride()),
        0,
        "SetStreamSource"
    );
    assert_eq!(h.set_indices(&ib), 0, "SetIndices");
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 4, 0, 2),
            0,
            "DIP"
        );
    });
    assert_eq!(
        h.read_pixel(320, 240),
        MAGENTA,
        "indexed quad renders magenta"
    );
    assert_eq!(h.read_pixel(10, 10), BLUE, "outside quad stays background");
}

/// Two queued draws retain the indices each saw across an overlapping plain partial lock.
#[test]
fn dynamic_index_buffer_partial_lock_preserves_queued_indices() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    vb.lock(0, 0, 0).write(&side_by_side_triangles(RED, GREEN));
    let ib = h.create_index_buffer(
        12,
        D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
        D3DFMT_INDEX16,
        D3DPOOL_DEFAULT,
    );
    ib.lock(0, 0, D3DLOCK_DISCARD)
        .write(&[0_u16, 0, 0, 0, 1, 2]);
    arm_two_triangles(&h, &vb);
    assert_eq!(h.set_indices(&ib), D3D_OK);
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 3, 1),
            D3D_OK
        );
        ib.lock(6, 6, 0).write(&[3_u16, 4, 5]);
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 3, 1),
            D3D_OK
        );
    });
    assert_eq!(
        h.read_pixel(160, 280),
        RED,
        "the first draw keeps its left triangle"
    );
    assert_eq!(
        h.read_pixel(480, 280),
        GREEN,
        "the second draw reads its right triangle"
    );
}

/// A NOOVERWRITE refill of indices a draw read before a lock without that flag.
///
/// In one frame:
///
/// 1. Draw the left triangle from indices 24 to 26 (bytes 48 to 54).
/// 2. Lock bytes 12 to 18 with `flags`, plain or `D3DLOCK_READONLY`, and
///    write or read them. The window misses the first draw's indices, so the
///    lock maps the backing in place, and as a lock without NOOVERWRITE it
///    leaves the first draw outside the promise of every later NOOVERWRITE
///    lock.
/// 3. Draw the degenerate triangle at index 6, which shows nothing. It is
///    the draw since that lock, the one the promise covers.
/// 4. Rewrite the first draw's indices with the right triangle through a
///    NOOVERWRITE lock. D3D9 allows it, since that draw came before the lock
///    of step 2, and the first draw still reads the indices it was issued
///    with.
/// 5. Draw from index 24 again, which reads the refill.
fn reuse_indices_after_lock(flags: u32) {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    vb.lock(0, 0, 0).write(&side_by_side_triangles(RED, GREEN));
    let ib = h.create_index_buffer(64, D3DUSAGE_DYNAMIC, D3DFMT_INDEX16, D3DPOOL_DEFAULT);
    let mut indices = [0_u16; 32];
    indices[24..27].copy_from_slice(&[0, 1, 2]);
    ib.lock(0, 0, D3DLOCK_DISCARD).write(&indices);
    arm_two_triangles(&h, &vb);
    assert_eq!(h.set_indices(&ib), D3D_OK);
    h.render_once(BLUE, |d| {
        let draw = |start| {
            assert_eq!(
                d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, start, 1),
                D3D_OK
            );
        };
        draw(24);
        let mut head = ib.lock(12, 6, flags);
        if flags == D3DLOCK_READONLY {
            assert_eq!(head.read::<u16>(3), [0; 3]);
        } else {
            head.write(&[0_u16; 3]);
        }
        drop(head);
        draw(6);
        ib.lock(48, 6, D3DLOCK_NOOVERWRITE).write(&[3_u16, 4, 5]);
        draw(24);
    });
    assert_eq!(
        h.read_pixel(160, 280),
        RED,
        "the first draw keeps its indices"
    );
    assert_eq!(
        h.read_pixel(480, 280),
        GREEN,
        "the later draw reads the refill"
    );
}

/// A NOOVERWRITE refill after a plain lock keeps the indices of the draw queued before it.
#[test]
fn dynamic_index_buffer_nooverwrite_after_plain_lock_preserves_queued_indices() {
    reuse_indices_after_lock(0);
}

/// A NOOVERWRITE refill after a read-only lock keeps the indices of the draw queued before it.
#[test]
fn dynamic_index_buffer_nooverwrite_after_readonly_lock_preserves_queued_indices() {
    reuse_indices_after_lock(D3DLOCK_READONLY);
}

/// A NOOVERWRITE refill under an open NOOVERWRITE lock waits and keeps the open mapping.
///
/// The refill rewrites the indices of a draw queued before a plain lock
/// while another NOOVERWRITE lock is open, so it waits for that draw rather
/// than moving the buffer to fresh pages: the refill maps the backing in
/// place, the first draw keeps its triangle, and what the open lock writes
/// after the refill reaches the next draw.
#[test]
fn dynamic_index_buffer_nooverwrite_refill_under_an_open_lock_keeps_the_open_mapping() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    vb.lock(0, 0, 0).write(&side_by_side_triangles(RED, GREEN));
    let ib = h.create_index_buffer(64, D3DUSAGE_DYNAMIC, D3DFMT_INDEX16, D3DPOOL_DEFAULT);
    let mut indices = [0_u16; 32];
    indices[24..27].copy_from_slice(&[0, 1, 2]);
    let mut fill = ib.lock(0, 0, D3DLOCK_DISCARD);
    fill.write(&indices);
    let base = fill.mapped();
    drop(fill);
    arm_two_triangles(&h, &vb);
    assert_eq!(h.set_indices(&ib), D3D_OK);
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 24, 1),
            D3D_OK
        );
        ib.lock(12, 6, 0).write(&[0_u16; 3]);
        let mut open = ib.lock(0, 6, D3DLOCK_NOOVERWRITE);
        let mut refill = ib.lock(48, 6, D3DLOCK_NOOVERWRITE);
        assert_eq!(
            refill.mapped(),
            base.wrapping_add(48),
            "a refill under an open lock maps the backing the open lock maps"
        );
        refill.write(&[3_u16, 4, 5]);
        drop(refill);
        open.write(&[3_u16, 4, 5]);
        drop(open);
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 0, 1),
            D3D_OK
        );
    });
    assert_eq!(
        h.read_pixel(160, 280),
        RED,
        "the first draw keeps the indices it was issued with"
    );
    assert_eq!(
        h.read_pixel(480, 280),
        GREEN,
        "the next draw reads what the open lock wrote after the refill"
    );
    let after = ib.lock(0, 0, D3DLOCK_READONLY).read::<u16>(27);
    assert_eq!(after[..3], [3, 4, 5], "the open lock's write");
    assert_eq!(after[24..], [3, 4, 5], "the refill");
}

/// A NOOVERWRITE lock beside the indices a draw read before a plain lock keeps the backing.
#[test]
fn dynamic_index_buffer_nooverwrite_lock_beside_reads_before_a_plain_lock_writes_in_place() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    vb.lock(0, 0, 0).write(&side_by_side_triangles(RED, GREEN));
    let ib = h.create_index_buffer(64, D3DUSAGE_DYNAMIC, D3DFMT_INDEX16, D3DPOOL_DEFAULT);
    let mut indices = [0_u16; 32];
    indices[24..27].copy_from_slice(&[0, 1, 2]);
    let mut fill = ib.lock(0, 0, D3DLOCK_DISCARD);
    fill.write(&indices);
    let base = fill.mapped();
    drop(fill);
    arm_two_triangles(&h, &vb);
    assert_eq!(h.set_indices(&ib), D3D_OK);
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 24, 1),
            D3D_OK
        );
        ib.lock(12, 6, 0).write(&[0_u16; 3]);
        let mut append = ib.lock(30, 6, D3DLOCK_NOOVERWRITE);
        assert_eq!(
            append.mapped(),
            base.wrapping_add(30),
            "a NOOVERWRITE lock beside the earlier draw's indices maps the backing they live in"
        );
        append.write(&[3_u16, 4, 5]);
        drop(append);
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 15, 1),
            D3D_OK
        );
    });
    assert_eq!(
        h.read_pixel(160, 280),
        RED,
        "the draw before the plain lock reads its left triangle"
    );
    assert_eq!(
        h.read_pixel(480, 280),
        GREEN,
        "the draw after the NOOVERWRITE lock reads its right triangle"
    );
}

/// A still-open append lock remains writable after an overlapping nested lock.
#[test]
fn dynamic_index_buffer_nested_partial_lock_keeps_the_open_mapping() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    vb.lock(0, 0, 0).write(&side_by_side_triangles(RED, GREEN));
    let ib = h.create_index_buffer(12, D3DUSAGE_DYNAMIC, D3DFMT_INDEX16, D3DPOOL_DEFAULT);
    ib.lock(0, 0, D3DLOCK_DISCARD)
        .write(&[0_u16, 1, 2, 0, 0, 0]);
    arm_two_triangles(&h, &vb);
    assert_eq!(h.set_indices(&ib), D3D_OK);
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 0, 1),
            D3D_OK
        );
        let mut tail = ib.lock(6, 6, D3DLOCK_NOOVERWRITE);
        ib.lock(2, 2, 0).write(&[0_u16]);
        tail.write(&[3_u16, 4, 5]);
        drop(tail);
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 3, 1),
            D3D_OK
        );
    });
    assert_eq!(h.read_pixel(160, 280), RED);
    assert_eq!(h.read_pixel(480, 280), GREEN);
    assert_eq!(
        ib.lock(0, 0, D3DLOCK_READONLY).read::<u16>(6),
        [0, 0, 2, 3, 4, 5]
    );
}

/// A plain partial lock beside the indices a queued draw reads keeps the buffer's backing.
#[test]
fn dynamic_index_buffer_partial_lock_beside_queued_indices_writes_in_place() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    vb.lock(0, 0, 0).write(&side_by_side_triangles(RED, GREEN));
    let ib = h.create_index_buffer(
        12,
        D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
        D3DFMT_INDEX16,
        D3DPOOL_DEFAULT,
    );
    let mut fill = ib.lock(0, 0, D3DLOCK_DISCARD);
    fill.write(&[0_u16, 1, 2, 0, 0, 0]);
    let base = fill.mapped();
    drop(fill);
    arm_two_triangles(&h, &vb);
    assert_eq!(h.set_indices(&ib), D3D_OK);
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 0, 1),
            D3D_OK
        );
        let mut tail = ib.lock(6, 6, 0);
        assert_eq!(
            tail.mapped(),
            base.wrapping_add(6),
            "a lock beside the queued indices maps the backing they live in"
        );
        tail.write(&[3_u16, 4, 5]);
        drop(tail);
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 3, 1),
            D3D_OK
        );
    });
    assert_eq!(
        h.read_pixel(160, 280),
        RED,
        "the first draw reads its left triangle"
    );
    assert_eq!(
        h.read_pixel(480, 280),
        GREEN,
        "the second draw reads the indices written beside the first"
    );
}

/// A DISCARD lock taken while another lock is open still moves the buffer to fresh pages.
#[test]
fn dynamic_index_buffer_discard_lock_under_an_open_lock_renames() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    vb.lock(0, 0, 0).write(&side_by_side_triangles(RED, GREEN));
    let ib = h.create_index_buffer(
        12,
        D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
        D3DFMT_INDEX16,
        D3DPOOL_DEFAULT,
    );
    let mut fill = ib.lock(0, 0, D3DLOCK_DISCARD);
    fill.write(&[0_u16, 1, 2, 0, 0, 0]);
    let base = fill.mapped();
    drop(fill);
    arm_two_triangles(&h, &vb);
    assert_eq!(h.set_indices(&ib), D3D_OK);
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 0, 1),
            D3D_OK
        );
        let open = ib.lock(6, 6, D3DLOCK_NOOVERWRITE);
        let mut refill = ib.lock(0, 0, D3DLOCK_DISCARD);
        assert_ne!(
            refill.mapped(),
            base,
            "a DISCARD lock over a queued draw maps fresh pages, another lock open or not"
        );
        refill.write(&[0_u16, 0, 0, 3, 4, 5]);
        drop(refill);
        drop(open);
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 3, 1),
            D3D_OK
        );
    });
    assert_eq!(
        h.read_pixel(160, 280),
        RED,
        "the first draw keeps the indices of the pages it was queued against"
    );
    assert_eq!(
        h.read_pixel(480, 280),
        GREEN,
        "the second draw reads the refilled pages"
    );
}

/// Let the frames so far retire on the GPU and their retention run.
fn retire_queued_frames(h: &Harness) {
    let _ = h.read_pixel(0, 0);
    for _ in 0..RETIRE_PRESENTS {
        h.render_once(BLUE, |_| {});
    }
}

/// Draw from the bound vertex buffer, then refill it through a DISCARD lock that draw contends.
///
/// The refill must map pages other than `open`, the pages an earlier lock
/// still holds open: a recycled allocation handed out there would alias the
/// open lock's pointer with the live backing.
fn draw_then_refill_vertices(h: &Harness, vb: &VertexBuffer<'_>, open: *mut u8, color: u32) {
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive(D3DPT_TRIANGLELIST, 0, 1), D3D_OK);
        let mut refill = vb.lock(0, 0, D3DLOCK_DISCARD);
        assert_ne!(
            refill.mapped(),
            open,
            "a DISCARD lock over a queued draw maps pages the open lock does not address"
        );
        refill.write(&solid_triangle(color));
        assert_eq!(refill.unlock(), D3D_OK, "the DISCARD lock's Unlock");
    });
}

/// A NOOVERWRITE lock's pointer stays usable after a DISCARD lock renames the buffer under it.
///
/// The DISCARD lock comes while a draw of the same frame still reads the
/// buffer, so it moves the buffer to fresh pages, and the open lock's pointer
/// addresses the pages it replaced. Those stay allocated until that lock's
/// `Unlock`, frames after the draw that read them retired. Freed early, they
/// would go back to the page-box pool, and the next rename of a buffer this
/// size would take them as its fresh pages; the second rename here checks
/// that it does not, and that the open lock's writes reach no later draw.
/// The buffer has a pool class of its own, so no other test's rename can
/// take the freed pages first.
#[test]
fn dynamic_vertex_buffer_lock_pointer_outlives_a_rename_under_it() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(
        RENAMED_VB_PAGES * PAGE_BYTES,
        D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
        FVF,
        D3DPOOL_DEFAULT,
    );
    vb.lock(0, 0, D3DLOCK_DISCARD).write(&solid_triangle(GREEN));
    arm_diffuse(&h);
    assert_eq!(h.set_stream_source(0, &vb, 0, stride()), D3D_OK);
    let mut open = vb.lock(0, 0, D3DLOCK_NOOVERWRITE);
    let base = open.mapped();
    draw_then_refill_vertices(&h, &vb, base, RED);
    retire_queued_frames(&h);
    draw_then_refill_vertices(&h, &vb, base, YELLOW);

    open.write(&solid_triangle(MAGENTA));
    assert!(
        open.read::<Vertex>(3).iter().all(|v| v.color == MAGENTA),
        "the open lock's pointer reads back what was written through it"
    );
    assert_eq!(open.unlock(), D3D_OK, "the last Unlock");

    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive(D3DPT_TRIANGLELIST, 0, 1), D3D_OK);
    });
    assert_eq!(
        h.read_pixel(320, 280),
        YELLOW,
        "the draw reads the last DISCARD refill, not what the open lock wrote"
    );
    retire_queued_frames(&h);
}

/// The index-buffer form of [`dynamic_vertex_buffer_lock_pointer_outlives_a_rename_under_it`].
#[test]
fn dynamic_index_buffer_lock_pointer_outlives_a_rename_under_it() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    vb.lock(0, 0, 0).write(&side_by_side_triangles(RED, GREEN));
    let ib = h.create_index_buffer(
        RENAMED_IB_PAGES * PAGE_BYTES,
        D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
        D3DFMT_INDEX16,
        D3DPOOL_DEFAULT,
    );
    ib.lock(0, 0, D3DLOCK_DISCARD)
        .write(&[0_u16, 1, 2, 0, 1, 2]);
    arm_two_triangles(&h, &vb);
    assert_eq!(h.set_indices(&ib), D3D_OK);
    let mut open = ib.lock(0, 0, D3DLOCK_NOOVERWRITE);
    let base = open.mapped();
    draw_then_refill_indices(&h, &ib, base, &[3, 4, 5, 3, 4, 5]);
    retire_queued_frames(&h);
    draw_then_refill_indices(&h, &ib, base, &[0, 1, 2, 0, 1, 2]);

    open.write(&[3_u16, 4, 5, 3, 4, 5]);
    assert_eq!(
        open.read::<u16>(6),
        [3, 4, 5, 3, 4, 5],
        "the open lock's pointer reads back what was written through it"
    );
    assert_eq!(open.unlock(), D3D_OK, "the last Unlock");

    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 0, 1),
            D3D_OK
        );
    });
    assert_eq!(
        h.read_pixel(160, 280),
        RED,
        "the draw reads the last DISCARD refill"
    );
    assert_eq!(
        h.read_pixel(480, 280),
        BLUE,
        "the indices written through the open lock stay in the replaced pages"
    );
    retire_queued_frames(&h);
}

/// The index-buffer form of [`draw_then_refill_vertices`], drawing the first triangle of `ib`.
fn draw_then_refill_indices(h: &Harness, ib: &IndexBuffer<'_>, open: *mut u8, indices: &[u16]) {
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 0, 1),
            D3D_OK
        );
        let mut refill = ib.lock(0, 0, D3DLOCK_DISCARD);
        assert_ne!(
            refill.mapped(),
            open,
            "a DISCARD lock over a queued draw maps pages the open lock does not address"
        );
        refill.write(indices);
        assert_eq!(refill.unlock(), D3D_OK, "the DISCARD lock's Unlock");
    });
}

/// A 32-bit index buffer's overlapping plain partial lock keeps each queued draw's indices.
#[test]
fn dynamic_index32_buffer_partial_lock_preserves_queued_indices() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    vb.lock(0, 0, 0).write(&side_by_side_triangles(RED, GREEN));
    let ib = h.create_index_buffer(24, D3DUSAGE_DYNAMIC, D3DFMT_INDEX32, D3DPOOL_DEFAULT);
    // The first three indices are a degenerate triangle no draw reads; they
    // are nonzero so the readback tells a preserved copy from fresh zeros.
    ib.lock(0, 0, D3DLOCK_DISCARD)
        .write(&[1_u32, 1, 1, 0, 1, 2]);
    arm_two_triangles(&h, &vb);
    assert_eq!(h.set_indices(&ib), D3D_OK);
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 3, 1),
            D3D_OK
        );
        ib.lock(12, 12, 0).write(&[3_u32, 4, 5]);
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 3, 1),
            D3D_OK
        );
    });
    assert_eq!(
        h.read_pixel(160, 280),
        RED,
        "the first draw keeps its left triangle"
    );
    assert_eq!(
        h.read_pixel(480, 280),
        GREEN,
        "the second draw reads its right triangle"
    );
    assert_eq!(
        ib.lock(0, 0, D3DLOCK_READONLY).read::<u32>(6),
        [1, 1, 1, 3, 4, 5],
        "the indices outside the lock window survive the rename"
    );
}

/// A managed index buffer stores its priority the way a managed vertex buffer does.
///
/// `SetPriority` returns the value it replaces and `GetPriority` reads the
/// stored one back. Any other pool keeps both at `0` and discards the write.
#[test]
fn managed_index_buffer_priority_round_trips() {
    let h = Harness::new();
    let managed = h.create_index_buffer(64, 0, D3DFMT_INDEX16, D3DPOOL_MANAGED);
    assert_eq!(managed.priority(), 0, "a managed index buffer starts at 0");
    assert_eq!(
        managed.set_priority(3),
        0,
        "SetPriority returns the previous 0"
    );
    assert_eq!(managed.priority(), 3, "GetPriority reads the stored value");
    assert_eq!(
        managed.set_priority(7),
        3,
        "SetPriority returns the previous 3"
    );
    assert_eq!(managed.priority(), 7, "GetPriority reads the new value");

    let default = h.create_index_buffer(64, D3DUSAGE_WRITEONLY, D3DFMT_INDEX16, D3DPOOL_DEFAULT);
    assert_eq!(
        default.set_priority(3),
        0,
        "a non-managed SetPriority returns 0"
    );
    assert_eq!(default.priority(), 0, "and discards the write");
}

#[test]
fn dynamic_vertex_buffer_discard_refill() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(
        stride() * 3,
        D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
        FVF,
        D3DPOOL_DEFAULT,
    );
    arm_diffuse(&h);
    assert_eq!(
        h.set_stream_source(0, &vb, 0, stride()),
        0,
        "SetStreamSource"
    );

    vb.lock(0, 0, D3DLOCK_DISCARD).write(&solid_triangle(GREEN));
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive(D3DPT_TRIANGLELIST, 0, 1), 0);
    });
    assert_eq!(h.read_pixel(320, 280), GREEN, "first fill is green");

    vb.lock(0, 0, D3DLOCK_DISCARD).write(&solid_triangle(RED));
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive(D3DPT_TRIANGLELIST, 0, 1), 0);
    });
    assert_eq!(h.read_pixel(320, 280), RED, "DISCARD refill shows red");
}

/// `buffer.ignoreLockBounds`: a write past the announced `Lock` range reaches the GPU (VB).
///
/// A `D3DPOOL_DEFAULT` non-`DYNAMIC` buffer is `Staged`: its CPU staging and
/// the device buffer the GPU reads are separate allocations, and only what
/// `Unlock` uploads ever crosses. A few D3D9-era titles write outside the
/// window they named at `Lock` and a real driver never noticed, because the
/// pointer it handed back was into the one allocation the GPU read. With the
/// option on, uploading only the announcement would leave the previous
/// triangle on screen here: the four announced bytes are vertex 0's `x`,
/// which both triangles share.
#[test]
fn staged_vertex_buffer_upload_ignores_the_announced_lock_range() {
    // `buffer.ignoreLockBounds` is off by default, so this test asks for it.
    let h = Harness::with_config("buffer.ignoreLockBounds=true");
    let vb = h.create_vertex_buffer(stride() * 3, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    arm_diffuse(&h);
    assert_eq!(
        h.set_stream_source(0, &vb, 0, stride()),
        0,
        "SetStreamSource"
    );

    // Whole-buffer fill, so the device buffer holds a known triangle.
    vb.lock(0, 0, 0).write(&solid_triangle(GREEN));
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_primitive(D3DPT_TRIANGLELIST, 0, 1),
            0,
            "DrawPrimitive after the whole-buffer fill"
        );
    });
    assert_eq!(
        h.read_pixel(320, 280),
        GREEN,
        "whole-buffer fill draws green"
    );

    // Announce four bytes at offset 0, write all three vertices.
    vb.lock(0, 4, 0).write(&solid_triangle(RED));
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_primitive(D3DPT_TRIANGLELIST, 0, 1),
            0,
            "DrawPrimitive after the narrow-announcement refill"
        );
    });
    assert_eq!(
        h.read_pixel(320, 280),
        RED,
        "the vertices written past the announced Lock range reached the GPU"
    );
}

/// `buffer.ignoreLockBounds`: a write past the announced `Lock` range reaches the GPU (IB).
///
/// Same shape as the vertex-buffer case, and it needs the same option on.
/// Both index triples start at vertex 0, so the two announced bytes carry no
/// change and an announcement-only upload leaves the first triangle
/// selected.
#[test]
fn staged_index_buffer_upload_ignores_the_announced_lock_range() {
    // `buffer.ignoreLockBounds` is off by default, so this test asks for it.
    let h = Harness::with_config("buffer.ignoreLockBounds=true");
    // Two disjoint triangles sharing vertex 0 (top centre): 0-1-2 fills the
    // left of the screen, 0-3-2 the right, with the shared v0-v2 edge as the
    // boundary. Culling off so neither winding matters.
    let verts = [
        Vertex {
            x: 0.0,
            y: 0.9,
            z: 0.5,
            color: MAGENTA,
        },
        Vertex {
            x: -0.9,
            y: -0.9,
            z: 0.5,
            color: MAGENTA,
        },
        Vertex {
            x: -0.05,
            y: -0.9,
            z: 0.5,
            color: MAGENTA,
        },
        Vertex {
            x: 0.9,
            y: -0.9,
            z: 0.5,
            color: MAGENTA,
        },
    ];
    let left: [u16; 3] = [0, 1, 2];
    let right: [u16; 3] = [0, 3, 2];
    // Well inside each triangle at y = 400 of the 640x480 backbuffer, where
    // the left one spans x in [69, 306] and the right one x in [306, 571].
    let (in_left, in_right) = ((150, 400), (450, 400));

    let vb = h.create_vertex_buffer(stride() * 4, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    vb.lock(0, 0, 0).write(&verts);
    let ib = h.create_index_buffer(6, D3DUSAGE_WRITEONLY, D3DFMT_INDEX16, D3DPOOL_DEFAULT);
    ib.lock(0, 0, 0).write(&left);

    arm_diffuse(&h);
    assert_eq!(
        h.set_render_state(D3DRS_CULLMODE, D3DCULL_NONE),
        0,
        "culling off"
    );
    assert_eq!(
        h.set_stream_source(0, &vb, 0, stride()),
        0,
        "SetStreamSource"
    );
    assert_eq!(h.set_indices(&ib), 0, "SetIndices");

    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 4, 0, 1),
            0,
            "DIP after the whole-buffer fill"
        );
    });
    assert_eq!(
        h.read_pixel(in_left.0, in_left.1),
        MAGENTA,
        "indices 0-1-2 fill the left triangle"
    );
    assert_eq!(
        h.read_pixel(in_right.0, in_right.1),
        BLUE,
        "the right triangle is background before the reindex"
    );

    // Announce two bytes at offset 0, write all three indices.
    ib.lock(0, 2, 0).write(&right);
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 4, 0, 1),
            0,
            "DIP after the narrow-announcement reindex"
        );
    });
    assert_eq!(
        h.read_pixel(in_right.0, in_right.1),
        MAGENTA,
        "the indices written past the announced Lock range reached the GPU"
    );
    assert_eq!(
        h.read_pixel(in_left.0, in_left.1),
        BLUE,
        "the left triangle is gone once indices 0-3-2 are the ones drawn"
    );
}

#[test]
fn vertex_buffer_desc_round_trips() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 3, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    let (hr, desc) = vb.desc();
    assert_eq!(hr, 0, "GetDesc");
    assert_eq!(desc.size, stride() * 3, "size");
    assert_eq!(desc.fvf, FVF, "fvf");
    assert_eq!(desc.pool, D3DPOOL_DEFAULT, "pool");
    assert_eq!(desc.resource_type, D3DRTYPE_VERTEXBUFFER, "resource type");
    assert_ne!(
        desc.usage & D3DUSAGE_WRITEONLY,
        0,
        "WRITEONLY usage retained"
    );
}

#[test]
fn index_buffer_desc_round_trips() {
    let h = Harness::new();
    let ib = h.create_index_buffer(12, D3DUSAGE_WRITEONLY, D3DFMT_INDEX16, D3DPOOL_DEFAULT);
    let (hr, desc) = ib.desc();
    assert_eq!(hr, 0, "GetDesc");
    assert_eq!(desc.size, 12, "size");
    assert_eq!(desc.format, D3DFMT_INDEX16, "format");
    assert_eq!(desc.pool, D3DPOOL_DEFAULT, "pool");
    assert_eq!(desc.resource_type, D3DRTYPE_INDEXBUFFER, "resource type");
}

#[test]
fn stream_source_higher_index_roundtrips() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 3, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);

    // Higher streams (1..max_streams) round-trip their binding. A caller that
    // binds a higher stream and reads it back — relying on the binding to
    // outlive its own Release — must see the buffer.
    assert_eq!(
        h.set_stream_source(1, &vb, 8, stride()),
        D3D_OK,
        "stream 1 accepted",
    );
    let (hr, got, offset, stride_out) = h.get_stream_source(1);
    assert_eq!(hr, D3D_OK, "GetStreamSource(1) bound");
    assert_eq!(
        got.expect("stream 1 bound").as_ptr(),
        vb.as_ptr(),
        "GetStreamSource(1) returns the bound VB",
    );
    assert_eq!(
        (offset, stride_out),
        (8, stride()),
        "stream 1 offset/stride round-trip",
    );

    // A NULL bind clears the buffer but retains offset/stride (same quirk as
    // stream 0).
    assert_eq!(h.set_stream_source_null(1, 0, 0), D3D_OK);
    let (hr, got, offset, stride_out) = h.get_stream_source(1);
    assert_eq!(hr, D3D_OK, "GetStreamSource(1) after NULL bind");
    assert!(got.is_none(), "stream 1 cleared");
    assert_eq!(
        (offset, stride_out),
        (8, stride()),
        "stream 1 offset/stride retained across a NULL bind",
    );

    // A stream index at or beyond max_streams (16) is out of range → INVALIDCALL.
    assert_eq!(
        h.set_stream_source(16, &vb, 0, stride()),
        D3DERR_INVALIDCALL,
        "stream index >= max_streams rejected",
    );
}

#[test]
fn buffer_getters_roundtrip() {
    let h = Harness::new();

    // Unbound: both succeed and report "nothing bound" (NULL out-pointer).
    let (hr, vb, offset, stride_out) = h.get_stream_source(0);
    assert_eq!(hr, D3D_OK, "GetStreamSource(0) unbound");
    assert!(vb.is_none(), "no stream bound");
    assert_eq!((offset, stride_out), (0, 0), "unbound offset/stride zeroed");
    let (hr, ib) = h.get_indices();
    assert_eq!(hr, D3D_OK, "GetIndices unbound");
    assert!(ib.is_none(), "no index buffer bound");

    // Bound: the getter hands back the same object plus the offset/stride.
    let vb = h.create_vertex_buffer(stride() * 3, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    assert_eq!(h.set_stream_source(0, &vb, 4, stride()), D3D_OK);
    let (hr, got, offset, stride_out) = h.get_stream_source(0);
    assert_eq!(hr, D3D_OK, "GetStreamSource(0) bound");
    assert_eq!(
        got.expect("stream 0 bound").as_ptr(),
        vb.as_ptr(),
        "GetStreamSource returns the bound VB",
    );
    assert_eq!(
        (offset, stride_out),
        (4, stride()),
        "offset/stride round-trip"
    );

    let ib = h.create_index_buffer(64, D3DUSAGE_DYNAMIC, D3DFMT_INDEX16, D3DPOOL_DEFAULT);
    assert_eq!(h.set_indices(&ib), D3D_OK);
    let (hr, got) = h.get_indices();
    assert_eq!(hr, D3D_OK, "GetIndices bound");
    assert_eq!(
        got.expect("index buffer bound").as_ptr(),
        ib.as_ptr(),
        "GetIndices returns the bound IB",
    );

    // Clearing the stream source with a NULL buffer retains the previous
    // offset/stride (a D3D9 quirk): GetStreamSource reports a NULL buffer but
    // the last non-null stride.
    assert_eq!(h.set_stream_source_null(0, 0, 0), D3D_OK);
    let (hr, got, offset, stride_out) = h.get_stream_source(0);
    assert_eq!(hr, D3D_OK, "GetStreamSource(0) after NULL bind");
    assert!(got.is_none(), "stream 0 cleared");
    assert_eq!(
        (offset, stride_out),
        (4, stride()),
        "offset/stride retained across a NULL stream-source bind",
    );
}

/// The two triangles `released_backing_*` draws, side by side and disjoint.
///
/// The left one covers pixel (160, 280), the right one (480, 280), so a
/// readback at each says which half of the buffer the GPU is reading.
fn side_by_side_triangles(left: u32, right: u32) -> [Vertex; 6] {
    let tri = |centre: f32, color: u32| {
        [
            Vertex {
                x: centre - 0.4,
                y: -0.5,
                z: 0.5,
                color,
            },
            Vertex {
                x: centre + 0.4,
                y: -0.5,
                z: 0.5,
                color,
            },
            Vertex {
                x: centre,
                y: 0.5,
                z: 0.5,
                color,
            },
        ]
    };
    let [l0, l1, l2] = tri(-0.5, left);
    let [r0, r1, r2] = tri(0.5, right);
    [l0, l1, l2, r0, r1, r2]
}

/// Arm the fixed-function pipeline and bind `vb` as the only stream, culling off.
fn arm_two_triangles(h: &Harness, vb: &VertexBuffer<'_>) {
    arm_diffuse(h);
    assert_eq!(
        h.set_render_state(D3DRS_CULLMODE, D3DCULL_NONE),
        0,
        "cull off"
    );
    assert_eq!(
        h.set_stream_source(0, vb, 0, stride()),
        0,
        "SetStreamSource"
    );
}

/// Draw both triangles and read the pixel at the centre of each.
fn draw_and_sample(h: &Harness) -> (u32, u32) {
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_primitive(D3DPT_TRIANGLELIST, 0, 2),
            0,
            "DrawPrimitive of both triangles"
        );
    });
    (h.read_pixel(160, 280), h.read_pixel(480, 280))
}

/// A sub-range refill of a released backing leaves the rest of the buffer alone.
///
/// A `D3DPOOL_DEFAULT` `D3DUSAGE_WRITEONLY` non-`DYNAMIC` buffer releases its
/// CPU staging once an upload has carried every byte: D3D9 promises no
/// readback, and inside a 32-bit title the copy competes with the title's own
/// address space. The next `Lock` re-creates the staging with nothing in it, so
/// the upload has to stay inside the window that `Lock` announced. The right
/// triangle's vertices are rewritten and the left triangle's, which no `Lock`
/// has touched since the release, must still be on the GPU.
#[test]
fn writeonly_default_vertex_buffer_keeps_the_half_a_sub_range_relock_leaves_alone() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    arm_two_triangles(&h, &vb);

    vb.lock(0, 0, 0)
        .write(&side_by_side_triangles(GREEN, MAGENTA));
    assert_eq!(
        draw_and_sample(&h),
        (GREEN, MAGENTA),
        "the whole-buffer fill draws both triangles"
    );

    // Announce the second triangle's three vertices and rewrite only those.
    let half = stride() * 3;
    vb.lock(half, half, 0)
        .write(&side_by_side_triangles(RED, RED)[3..]);
    assert_eq!(
        draw_and_sample(&h),
        (GREEN, RED),
        "the refilled half changes and the untouched half keeps its device bytes"
    );
}

/// A `SizeToLock` of zero past offset zero refills the tail without erasing the head.
///
/// `SizeToLock == 0` names no narrower window than "to the end of the buffer",
/// so an ordinary upload widens to the whole buffer rather than trusting it.
/// A backing re-created after a release holds zeros outside what this very
/// `Lock` writes, so widening there would push those zeros over the head of
/// the device buffer: the announced tail is the most the upload may carry.
#[test]
fn writeonly_default_vertex_buffer_keeps_its_head_across_a_zero_size_tail_relock() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    arm_two_triangles(&h, &vb);

    vb.lock(0, 0, 0)
        .write(&side_by_side_triangles(GREEN, MAGENTA));
    assert_eq!(
        draw_and_sample(&h),
        (GREEN, MAGENTA),
        "the whole-buffer fill draws both triangles"
    );

    // `SizeToLock == 0` from the halfway offset: the tail, announced the way
    // D3D9 documents it.
    vb.lock(stride() * 3, 0, 0)
        .write(&side_by_side_triangles(RED, RED)[3..]);
    assert_eq!(
        draw_and_sample(&h),
        (GREEN, RED),
        "the head of the device buffer survives a tail-only refill"
    );
}

/// `Reset` after a buffer released its backing, and buffers still work after it.
///
/// A released backing leaves the bytes on the GPU alone, so nothing can
/// re-upload them if the Metal device is recreated under them; that trade is
/// what the release path warns about once. `Reset` itself keeps the device and
/// its buffers, and D3D9 makes the application release its default-pool
/// resources first, so the outcome a caller sees is an ordinary `Reset`
/// followed by ordinary buffer draws.
#[test]
fn reset_after_a_released_backing_leaves_buffer_draws_working() {
    let h = Harness::new();
    let (width, height) = h.dims();
    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    arm_two_triangles(&h, &vb);
    vb.lock(0, 0, 0)
        .write(&side_by_side_triangles(GREEN, MAGENTA));
    assert_eq!(
        draw_and_sample(&h),
        (GREEN, MAGENTA),
        "the fill draws before the Reset"
    );

    // `Reset` rejects any outstanding application reference to a
    // `D3DPOOL_DEFAULT` resource, so the buffer goes first.
    drop(vb);
    assert_eq!(h.reset(width, height), D3D_OK, "Reset at the same size");

    let vb = h.create_vertex_buffer(stride() * 6, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    arm_two_triangles(&h, &vb);
    vb.lock(0, 0, 0).write(&side_by_side_triangles(RED, GREEN));
    assert_eq!(
        draw_and_sample(&h),
        (RED, GREEN),
        "a buffer created after the Reset fills and draws"
    );
}

/// The executable name the write-only buffer release test runs its workload under.
const BUFFER_RELEASE_CHILD_NAME: &str = "buffer-release.exe";

/// The executable name the managed buffer release test runs its workload under.
const MANAGED_RELEASE_CHILD_NAME: &str = "managed-buffer-release.exe";

/// The child's log filter: the encoder's cache records.
pub const BUFFER_RELEASE_LOG_FILTER: &str = "warn,mtld3d::unix=debug,mtld3d::unix::command=warn";

/// Write-only DEFAULT buffers created, filled, drawn and released round after round keep drawing.
///
/// Each buffer gives its CPU copy up after its upload, so its release retires
/// the device buffer the draws bound through an op in the frame rather than
/// through the retention queue that carries a backing. Every round draws a
/// fresh vertex and index buffer while the previous round's destroys are in
/// flight, and a `Reset` every few rounds recreates the implicit surfaces
/// around them, as a game does on every resolution change. A destroy that
/// took a live buffer's device buffer, or ran ahead of a draw that bound it,
/// shows as a wrong or missing triangle, and a release that reached no
/// destroy leaves the encoder's record of it missing from the log. The
/// workload runs in a process of its own, so the log it reads holds its
/// device's lines alone.
#[test]
fn writeonly_default_buffers_released_round_after_round_keep_drawing() {
    if running_as(BUFFER_RELEASE_CHILD_NAME) {
        buffer_release_workload(D3DUSAGE_WRITEONLY, D3DPOOL_DEFAULT);
        return;
    }
    run_in_private_log_child(BUFFER_RELEASE_CHILD_NAME, BUFFER_RELEASE_LOG_FILTER);
}

/// The same rounds with managed buffers, whose CPU copy lives until the release and ends with it.
///
/// A release that kept the copy for the GPU's sake would retire the device
/// buffer with it and leave the encoder's record out of the log.
#[test]
fn managed_buffers_released_round_after_round_keep_drawing() {
    if running_as(MANAGED_RELEASE_CHILD_NAME) {
        buffer_release_workload(0, D3DPOOL_MANAGED);
        return;
    }
    run_in_private_log_child(MANAGED_RELEASE_CHILD_NAME, BUFFER_RELEASE_LOG_FILTER);
}

/// Draw with a fresh pair of buffers per round, then wait for the record of every release.
fn buffer_release_workload(usage: u32, pool: u32) {
    const ROUNDS: u32 = 24;
    const INDICES: [u16; 6] = [0, 1, 2, 3, 4, 5];
    let h = Harness::new();
    let (width, height) = h.dims();
    for round in 0..ROUNDS {
        let (left, right) = if round % 2 == 0 {
            (GREEN, MAGENTA)
        } else {
            (RED, GREEN)
        };
        let vb = h.create_vertex_buffer(stride() * 6, usage, FVF, pool);
        vb.lock(0, 0, 0).write(&side_by_side_triangles(left, right));
        let ib = h.create_index_buffer(12, usage, D3DFMT_INDEX16, pool);
        ib.lock(0, 0, 0).write(&INDICES);
        arm_two_triangles(&h, &vb);
        assert_eq!(h.set_indices(&ib), 0, "SetIndices");
        h.render_once(BLUE, |d| {
            assert_eq!(
                d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 6, 0, 2),
                0,
                "DrawIndexedPrimitive of both triangles"
            );
        });
        assert_eq!(
            (h.read_pixel(160, 280), h.read_pixel(480, 280)),
            (left, right),
            "round {round} draws its own buffers"
        );
        drop(ib);
        drop(vb);
        if round % 8 == 7 {
            assert_eq!(h.reset(width, height), D3D_OK, "Reset after round {round}");
        }
    }
    // The last round's destroys ride the next frame the device sends.
    h.render_once(BLUE, |_| {});
    let _ = h.read_pixel(1, 1);
    let buffers = usize::try_from(ROUNDS * 2).expect("a small count");
    await_logged_lines("left the encoder cache; its device buffer retires", buffers);
}

/// The executable name the test of releases before an upload runs its workload under.
const NO_UPLOAD_CHILD_NAME: &str = "buffer-release-before-upload.exe";

/// The child's `memory.vbibRetentionCapMB`.
const NO_UPLOAD_CAP_MIB: u32 = 4;

/// Length of each buffer the tests of unwritten buffers release.
const UNWRITTEN_LEN: u32 = 256 << 10;

/// How many of them reach the child's cap.
const UNWRITTEN_PER_CAP: usize = ((NO_UPLOAD_CAP_MIB << 20) / UNWRITTEN_LEN) as usize;

/// Pairs of them one frame releases, four times the cap.
const UNWRITTEN_PAIRS: usize = 2 * UNWRITTEN_PER_CAP;

/// Buffers released before any upload count toward the cap an upload checks.
///
/// Each still has a device buffer until its submission retires. One frame
/// releases four times the cap in buffers made before it released the first,
/// with a small write to another buffer after each pair, so only those writes
/// check the cap. By the encoder's record, the last write has to be at least
/// two submissions behind the creates, which leaves room for the uploads that
/// take a parked copy and skip the check.
#[test]
fn buffers_released_before_an_upload_are_submitted_at_the_retention_cap() {
    if running_as(NO_UPLOAD_CHILD_NAME) {
        release_before_upload_workload();
        return;
    }
    let _turn = buffer_burst_turn();
    run_in_private_log_child_with(
        NO_UPLOAD_CHILD_NAME,
        BUFFER_RELEASE_LOG_FILTER,
        &format!("memory.vbibRetentionCapMB={NO_UPLOAD_CAP_MIB}"),
    );
}

/// Release a frame's worth of buffers nobody wrote between writes to another.
fn release_before_upload_workload() {
    let h = Harness::new();
    let written = h.create_vertex_buffer(stride() * 3, 0, FVF, D3DPOOL_MANAGED);
    let pairs: Vec<_> = (0..UNWRITTEN_PAIRS).map(|_| unwritten_pair(&h)).collect();
    for pair in pairs {
        drop(pair);
        written.lock(0, 0, 0).write(&solid_triangle(RED));
    }
    // A released buffer's record names its last use: the create for one
    // nobody wrote, the last write for this one.
    drop(written);
    h.render_once(BLUE, |_| {});
    let _ = h.read_pixel(1, 1);
    let submissions = await_released_buffers(2 * UNWRITTEN_PAIRS + 1);
    let (created, last_write) = (submissions[0], submissions[2 * UNWRITTEN_PAIRS]);
    assert!(
        last_write >= created + 2,
        "the frame's last write is in submission {last_write}, its creates in {created}"
    );
}

/// The executable name the test of creates and releases alone runs its workload under.
const CREATE_RELEASE_CHILD_NAME: &str = "buffer-create-release.exe";

/// Buffers released in a frame that writes to none count toward the cap a create checks.
///
/// One frame creates and releases four times the cap in vertex and index
/// buffers and does nothing else, so no upload and no rename checks the cap.
/// By the encoder's record of each release, no submission may carry more than
/// the cap: the create after the buffer that reaches it submits the frame.
/// Nor may the frame be in more than one part above the four that takes. A
/// released buffer that stayed counted after its submission would keep the
/// cap reached, and every later create would submit and wait for the GPU.
#[test]
fn buffers_released_without_an_upload_are_submitted_at_the_retention_cap() {
    if running_as(CREATE_RELEASE_CHILD_NAME) {
        create_release_workload();
        return;
    }
    let _turn = buffer_burst_turn();
    run_in_private_log_child_with(
        CREATE_RELEASE_CHILD_NAME,
        BUFFER_RELEASE_LOG_FILTER,
        &format!("memory.vbibRetentionCapMB={NO_UPLOAD_CAP_MIB}"),
    );
}

/// Create and release a frame's worth of buffers nobody wrote.
fn create_release_workload() {
    let h = Harness::new();
    for _ in 0..UNWRITTEN_PAIRS {
        drop(unwritten_pair(&h));
    }
    let parts = check_released_per_submission(&h, 2 * UNWRITTEN_PAIRS, UNWRITTEN_PER_CAP);
    let needed = 2 * UNWRITTEN_PAIRS / UNWRITTEN_PER_CAP;
    assert!(
        parts <= needed + 1,
        "the frame was submitted in {parts} parts where the cap asks for {needed}"
    );
}

/// A managed vertex buffer and a managed index buffer.
fn unwritten_pair(h: &Harness) -> (VertexBuffer<'_>, IndexBuffer<'_>) {
    (
        h.create_vertex_buffer(UNWRITTEN_LEN, 0, 0, D3DPOOL_MANAGED),
        h.create_index_buffer(UNWRITTEN_LEN, 0, D3DFMT_INDEX16, D3DPOOL_MANAGED),
    )
}

/// Present, and check that no submission carried more than `limit` of the `released` buffers.
///
/// Returns how many submissions carried some.
fn check_released_per_submission(h: &Harness, released: usize, limit: usize) -> usize {
    h.render_once(BLUE, |_| {});
    let _ = h.read_pixel(1, 1);
    let mut submissions: BTreeMap<u64, usize> = BTreeMap::new();
    for submission in await_released_buffers(released) {
        *submissions.entry(submission).or_default() += 1;
    }
    assert!(
        submissions.values().all(|&carried| carried <= limit),
        "released buffers per submission, at most {limit} allowed: {submissions:?}"
    );
    submissions.len()
}

/// The executable name the test of releases after an upload runs its workload under.
const UPLOADED_CHILD_NAME: &str = "buffer-release-after-upload.exe";

/// A buffer released after its upload counts toward the retention cap beside its upload copy.
///
/// One frame creates, writes and releases twice the cap in managed buffers.
/// The copy of an upload and the released buffer count alike, so half the cap
/// in buffers reaches it. By the encoder's record of each release, no
/// submission may carry more than three quarters of the cap. Counting the
/// copies alone would put a whole cap in one.
#[test]
fn buffers_released_after_an_upload_count_beside_their_upload_copies() {
    if running_as(UPLOADED_CHILD_NAME) {
        release_after_upload_workload();
        return;
    }
    let _turn = buffer_burst_turn();
    run_in_private_log_child_with(
        UPLOADED_CHILD_NAME,
        BUFFER_RELEASE_LOG_FILTER,
        &format!("memory.vbibRetentionCapMB={NO_UPLOAD_CAP_MIB}"),
    );
}

/// Release a frame's worth of written buffers, and count them per submission.
fn release_after_upload_workload() {
    const LEN: u32 = 256 << 10;
    const PER_CAP: usize = ((NO_UPLOAD_CAP_MIB << 20) / LEN) as usize;
    let h = Harness::new();
    for _ in 0..2 * PER_CAP {
        let vb = h.create_vertex_buffer(LEN, 0, 0, D3DPOOL_MANAGED);
        vb.lock(0, 0, 0).write(&solid_triangle(RED));
    }
    check_released_per_submission(&h, 2 * PER_CAP, PER_CAP * 3 / 4);
}

/// The submission each released buffer's device buffer waits for, in release order.
///
/// Waits until the encoder has logged `expected` of them. For a child under
/// [`BUFFER_RELEASE_LOG_FILTER`].
pub fn await_released_buffers(expected: usize) -> Vec<u64> {
    const RECORD: &str = "left the encoder cache; its device buffer retires behind submission ";
    await_logged_lines(RECORD, expected)
        .iter()
        .map(|line| {
            let (_, submission) = line.split_once(RECORD).expect("the needle");
            submission.trim().parse().expect("a submission's number")
        })
        .collect()
}

/// The executable name the test of a release after the last use runs its workload under.
const LATE_RELEASE_CHILD_NAME: &str = "buffer-release-after-last-use.exe";

/// A managed buffer released a frame after its last draw waits for that draw alone.
///
/// Three buffers are drawn in one frame. The first is released in that frame
/// and shows its submission. The managed vertex and index buffers released in
/// the next frame have to name the same submission, or a frame would hold the
/// device buffers of two. A write-only default buffer, which gave its CPU copy
/// up after its upload, waits for the frame of its release.
#[test]
fn a_managed_buffer_released_after_its_last_use_waits_for_that_use() {
    if running_as(LATE_RELEASE_CHILD_NAME) {
        late_release_workload();
        return;
    }
    run_in_private_log_child(LATE_RELEASE_CHILD_NAME, BUFFER_RELEASE_LOG_FILTER);
}

/// Draw with every buffer in one frame, and release all but the first in the next.
fn late_release_workload() {
    const INDICES: [u16; 3] = [0, 1, 2];
    let h = Harness::new();
    arm_diffuse(&h);
    let filled = |usage, pool| {
        let vb = h.create_vertex_buffer(stride() * 3, usage, FVF, pool);
        vb.lock(0, 0, 0).write(&solid_triangle(GREEN));
        vb
    };
    let bound_last = filled(0, D3DPOOL_MANAGED);
    let same_frame = filled(0, D3DPOOL_MANAGED);
    let managed = filled(0, D3DPOOL_MANAGED);
    let write_only = filled(D3DUSAGE_WRITEONLY, D3DPOOL_DEFAULT);
    let new_index_buffer = || {
        let ib = h.create_index_buffer(6, 0, D3DFMT_INDEX16, D3DPOOL_MANAGED);
        ib.lock(0, 0, 0).write(&INDICES);
        ib
    };
    let indices = new_index_buffer();
    let indices_bound_last = new_index_buffer();
    h.render_once(BLUE, |d| {
        assert_eq!(d.set_indices(&indices), D3D_OK, "SetIndices");
        for vb in [&same_frame, &managed, &write_only] {
            assert_eq!(d.set_stream_source(0, vb, 0, stride()), D3D_OK);
            assert_eq!(
                d.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 3, 0, 1),
                D3D_OK,
                "DrawIndexedPrimitive"
            );
        }
        assert_eq!(d.set_stream_source(0, &bound_last, 0, stride()), D3D_OK);
        assert_eq!(d.set_indices(&indices_bound_last), D3D_OK, "SetIndices");
        drop(same_frame);
    });
    h.render_once(BLUE, |_| {
        drop(managed);
        drop(indices);
        drop(write_only);
    });
    let _ = h.read_pixel(1, 1);
    let submissions = await_released_buffers(4);
    let drawn = submissions[0];
    assert_eq!(
        submissions,
        [drawn, drawn, drawn, drawn + 1],
        "submissions waited for by a buffer released in the frame of its draw, then by a managed \
         vertex buffer, a managed index buffer and a write-only one released in the next"
    );
}

#[test]
fn staged_full_allocation_overlap_preserves_draw_generations() {
    check_staged_overlap_refill(16_384, false);
}

#[test]
fn staged_partial_overlap_preserves_draw_generations() {
    check_staged_overlap_refill(16_384, true);
}

#[test]
fn staged_padded_overlap_preserves_draw_generations() {
    check_staged_overlap_refill(16_368, false);
}

/// An overlapping refill keeps prior draws on their original device buffer.
///
/// Partial refills also retain a second, untouched triangle after the rename.
fn check_staged_overlap_refill(length: u32, partial: bool) {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(length, D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT);
    let mut vertices: Vec<Vertex> = (0..length / stride())
        .map(|i| solid_triangle(MAGENTA)[i as usize % 3])
        .collect();
    vertices[..3].copy_from_slice(&solid_triangle(RED));
    vb.lock(0, 0, 0).write(&vertices);
    arm_diffuse(&h);
    assert_eq!(h.set_stream_source(0, &vb, 0, stride()), D3D_OK);
    h.render_once(BLUE, |d| {
        let viewport = |x| mtld3d_types::D3DVIEWPORT9 {
            x,
            y: 0,
            width: 200,
            height: 480,
            min_z: 0.0,
            max_z: 1.0,
        };
        assert_eq!(d.set_viewport(&viewport(0)), D3D_OK);
        assert_eq!(d.draw_primitive(D3DPT_TRIANGLELIST, 0, 1), D3D_OK);
        vertices[..3].copy_from_slice(&solid_triangle(GREEN));
        if partial {
            vb.lock(0, 3 * stride(), 0).write(&vertices[..3]);
        } else {
            vb.lock(0, 0, 0).write(&vertices);
        }
        assert_eq!(d.set_viewport(&viewport(220)), D3D_OK);
        assert_eq!(d.draw_primitive(D3DPT_TRIANGLELIST, 0, 1), D3D_OK);
        assert_eq!(d.set_viewport(&viewport(440)), D3D_OK);
        assert_eq!(d.draw_primitive(D3DPT_TRIANGLELIST, 3, 1), D3D_OK);
    });
    assert_eq!(
        h.read_pixel(100, 280),
        RED,
        "prior draw keeps its generation"
    );
    assert_eq!(h.read_pixel(320, 280), GREEN, "refill reaches later draws");
    assert_eq!(
        h.read_pixel(540, 280),
        MAGENTA,
        "untouched triangle survives"
    );
}
