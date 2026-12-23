//! Vertex and index buffers released before the frame that draws them is sent.
//!
//! The memory behind a released buffer goes back to the allocator while the
//! draws and uploads recorded from it are still queued, so every test here
//! releases right after the draw, inside the scene, and then creates and fills
//! buffers of the same sizes, which take that memory over. A draw or an upload
//! that still read it would show their red triangle or none.
//!
//! A small managed buffer has pages of its own here. `native/lock_memory.rs` runs the
//! same checks with small ones in a host's `Lock` memory, where they share pages.

use mtld3d_tests::{
    Harness, HarnessConfig, IndexBuffer, Vertex, VertexBuffer, assert_pixel_eq, spawn_scoped,
};
use mtld3d_types::{
    D3D_OK, D3DCREATE_HARDWARE_VERTEXPROCESSING, D3DCREATE_MULTITHREADED, D3DFMT_INDEX16,
    D3DFVF_DIFFUSE, D3DFVF_XYZ, D3DLOCK_DISCARD, D3DPOOL_DEFAULT, D3DPOOL_MANAGED,
    D3DPT_TRIANGLELIST, D3DRS_LIGHTING, D3DUSAGE_DYNAMIC, D3DUSAGE_WRITEONLY,
};

use super::device::{run_in_private_log_child_with, running_as};

const FVF: u32 = D3DFVF_XYZ | D3DFVF_DIFFUSE;
const BLUE: u32 = 0xFF00_00FF;
const GREEN: u32 = 0xFF00_FF00;
const RED: u32 = 0xFFFF_0000;

/// Rounds of each test, so memory of earlier rounds is reused as well.
const ROUNDS: usize = 8;
/// Buffers of each kind created after a release to take its memory over.
const REPLACEMENTS: usize = 16;

/// The managed buffers of each test: smaller than a page, and three pages.
const MANAGED: [Kind; 2] = [Kind::managed(2_000), Kind::managed(48 * 1024)];

/// The executable name the draw-time upload test runs its workload under.
const DRAW_TIME_UPLOAD_CHILD_NAME: &str = "buffer-release-draw-time-upload.exe";

/// The buffers a check creates.
pub struct Kind {
    vertex_bytes: u32,
    index_bytes: u32,
    usage: u32,
    pool: u32,
}

impl Kind {
    /// Default-pool vertex buffers of three pages of the allocator and index buffers of two.
    const fn default_pool(usage: u32) -> Self {
        Self {
            vertex_bytes: 48 * 1024,
            index_bytes: 32 * 1024,
            usage,
            pool: D3DPOOL_DEFAULT,
        }
    }

    /// Managed buffers of `bytes` each.
    pub const fn managed(bytes: u32) -> Self {
        Self {
            vertex_bytes: bytes,
            index_bytes: bytes,
            usage: 0,
            pool: D3DPOOL_MANAGED,
        }
    }
}

/// What happens to the drawn buffers between their draw and their release.
pub enum Before {
    /// Nothing: the upload of their first write is still queued.
    Nothing,
    /// A `Lock` each, written through and never ended.
    OpenLock,
    /// A `DISCARD` refill each, which renames the memory the draw reads.
    DiscardRefill,
}

fn stride() -> u32 {
    u32::try_from(size_of::<Vertex>()).expect("vertex stride fits u32")
}

/// Vertices of one centred triangle, repeated over a whole vertex buffer.
fn triangles(kind: &Kind, color: u32) -> Vec<Vertex> {
    let corner = |x: f32, y: f32| Vertex {
        x,
        y,
        z: 0.5,
        color,
    };
    let triangle = [corner(0.0, 0.5), corner(0.5, -0.5), corner(-0.5, -0.5)];
    let count = kind.vertex_bytes as usize / size_of::<Vertex>();
    triangle.into_iter().cycle().take(count).collect()
}

/// Indices that draw one triangle, repeated over a whole index buffer.
fn indices(kind: &Kind) -> Vec<u16> {
    (0..3).cycle().take(kind.index_bytes as usize / 2).collect()
}

/// Drive the fixed-function pipeline so a draw shows the vertex diffuse colour.
fn arm_diffuse(h: &Harness) {
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), D3D_OK, "lighting");
    assert_eq!(h.clear_texture(0), D3D_OK, "no texture");
    h.select_diffuse_stage(0);
    assert_eq!(h.set_fvf(FVF), D3D_OK, "SetFVF");
}

/// A vertex and an index buffer that draw a triangle of `color`.
fn buffers<'h>(h: &'h Harness, kind: &Kind, color: u32) -> (VertexBuffer<'h>, IndexBuffer<'h>) {
    let vertices = h.create_vertex_buffer(kind.vertex_bytes, kind.usage, FVF, kind.pool);
    vertices.lock(0, 0, 0).write(&triangles(kind, color));
    let indices_buffer =
        h.create_index_buffer(kind.index_bytes, kind.usage, D3DFMT_INDEX16, kind.pool);
    indices_buffer.lock(0, 0, 0).write(&indices(kind));
    (vertices, indices_buffer)
}

/// Bind both buffers and draw their first triangle.
fn draw(h: &Harness, (vertices, indices): &(VertexBuffer<'_>, IndexBuffer<'_>)) {
    assert_eq!(h.set_stream_source(0, vertices, 0, stride()), D3D_OK);
    assert_eq!(h.set_indices(indices), D3D_OK, "SetIndices");
    assert_eq!(
        h.draw_indexed_primitive(D3DPT_TRIANGLELIST, 0, 0, 3, 0, 1),
        D3D_OK,
        "DrawIndexedPrimitive"
    );
}

/// Draw green buffers, release them in the same scene, reuse their memory for red ones.
///
/// # Panics
///
/// Panics when a call fails or a draw shows anything but the released buffers' triangle.
pub fn check_released_buffers_keep_drawing(kind: &Kind, before: &Before) {
    let h = Harness::new();
    arm_diffuse(&h);
    // Bound in place of the drawn pair, since a bound buffer outlives its release.
    let bound = buffers(&h, kind, RED);
    for round in 0..ROUNDS {
        let mut replacements = Vec::new();
        h.render_once(BLUE, |_| {
            let drawn = buffers(&h, kind, GREEN);
            draw(&h, &drawn);
            assert_eq!(h.set_stream_source(0, &bound.0, 0, stride()), D3D_OK);
            assert_eq!(h.set_indices(&bound.1), D3D_OK, "SetIndices");
            match before {
                Before::Nothing => {}
                Before::OpenLock => {
                    let mut vertices = drawn.0.lock(0, 0, 0);
                    vertices.write(&triangles(kind, RED));
                    core::mem::forget(vertices);
                    core::mem::forget(drawn.1.lock(0, 0, 0));
                }
                Before::DiscardRefill => {
                    drawn
                        .0
                        .lock(0, 0, D3DLOCK_DISCARD)
                        .write(&triangles(kind, RED));
                    drawn.1.lock(0, 0, D3DLOCK_DISCARD).write(&indices(kind));
                }
            }
            drop(drawn);
            replacements.extend((0..REPLACEMENTS).map(|_| buffers(&h, kind, RED)));
        });
        assert_pixel_eq(
            h.read_pixel(320, 280),
            GREEN,
            &format!("round {round} draws the buffers it released"),
        );
        drop(replacements);
    }
}

/// A buffer whose first upload is still queued.
#[test]
fn a_managed_buffer_released_before_its_upload_runs_keeps_its_draw() {
    for kind in &MANAGED {
        check_released_buffers_keep_drawing(kind, &Before::Nothing);
    }
}

/// The same for a static default-pool buffer, which is uploaded the same way.
#[test]
fn a_static_default_buffer_released_before_its_upload_runs_keeps_its_draw() {
    check_released_buffers_keep_drawing(&Kind::default_pool(0), &Before::Nothing);
}

/// The writes of a lock that never ends reach no draw, and the draw before it stays.
#[test]
fn a_managed_buffer_released_while_locked_keeps_its_draw() {
    for kind in &MANAGED {
        check_released_buffers_keep_drawing(kind, &Before::OpenLock);
    }
}

/// A dynamic buffer, whose own memory the GPU reads in place.
#[test]
fn a_dynamic_buffer_released_after_its_draw_keeps_it() {
    check_released_buffers_keep_drawing(
        &Kind::default_pool(D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY),
        &Before::Nothing,
    );
}

/// The same with the memory the draw reads already replaced by a rename.
#[test]
fn a_dynamic_buffer_released_after_a_discard_rename_keeps_its_draw() {
    check_released_buffers_keep_drawing(
        &Kind::default_pool(D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY),
        &Before::DiscardRefill,
    );
}

/// Under `buffer.drawTimeUpload` the draw, not `Unlock`, makes the copy its upload reads.
#[test]
fn a_released_buffer_keeps_its_draw_under_draw_time_upload() {
    if running_as(DRAW_TIME_UPLOAD_CHILD_NAME) {
        for kind in &MANAGED {
            check_released_buffers_keep_drawing(kind, &Before::Nothing);
        }
        return;
    }
    run_in_private_log_child_with(
        DRAW_TIME_UPLOAD_CHILD_NAME,
        "warn",
        "buffer.drawTimeUpload=true",
    );
}

/// The last `Release` comes from a second thread while the first one creates and fills buffers.
#[test]
fn a_buffer_released_on_another_thread_keeps_its_draw() {
    MANAGED.iter().for_each(check_a_release_on_another_thread);
}

/// Draw a green vertex buffer and release it on a second thread, while this one creates red ones.
///
/// # Panics
///
/// Panics when a call fails or the draw shows anything but the released buffer's triangle.
pub fn check_a_release_on_another_thread(kind: &Kind) {
    let h = Harness::create(&HarnessConfig {
        behavior_flags: D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED,
        ..HarnessConfig::default()
    });
    arm_diffuse(&h);
    let shared = h.shared();
    let bound = buffers(&h, kind, RED);
    for round in 0..ROUNDS {
        let mut replacements = Vec::new();
        h.render_once(BLUE, |_| {
            let drawn = buffers(&h, kind, GREEN);
            draw(&h, &drawn);
            assert_eq!(h.set_stream_source(0, &bound.0, 0, stride()), D3D_OK);
            let released = shared.hand_over_vertex_buffer(drawn.0);
            std::thread::scope(|scope| {
                let worker = spawn_scoped(scope, move || drop(released));
                replacements.extend((0..REPLACEMENTS).map(|_| buffers(&h, kind, RED)));
                worker.join().expect("the releasing thread panicked");
            });
        });
        assert_pixel_eq(
            h.read_pixel(320, 280),
            GREEN,
            &format!("round {round} draws the buffer the other thread released"),
        );
        drop(replacements);
    }
}
