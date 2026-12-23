//! Vertex and index buffers released before the frame that draws them is sent.
//!
//! The memory behind a released buffer goes back to the allocator while the
//! draws and uploads recorded from it are still queued, so every test here
//! releases right after the draw, inside the scene, and then creates and fills
//! buffers of the same sizes, which take that memory over. A draw or an upload
//! that still read it would show their red triangle or none.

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

/// The length of every vertex buffer here, three pages of the allocator.
const VERTEX_BYTES: u32 = 48 * 1024;
/// The length of every index buffer here.
const INDEX_BYTES: u32 = 32 * 1024;
/// Rounds of each test, so memory of earlier rounds is reused as well.
const ROUNDS: usize = 8;
/// Buffers of each kind created after a release to take its memory over.
const REPLACEMENTS: usize = 16;

/// The executable name the draw-time upload test runs its workload under.
const DRAW_TIME_UPLOAD_CHILD_NAME: &str = "buffer-release-draw-time-upload.exe";

/// What happens to the drawn buffers between their draw and their release.
enum Before {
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
fn triangles(color: u32) -> Vec<Vertex> {
    let corner = |x: f32, y: f32| Vertex {
        x,
        y,
        z: 0.5,
        color,
    };
    let triangle = [corner(0.0, 0.5), corner(0.5, -0.5), corner(-0.5, -0.5)];
    let count = VERTEX_BYTES as usize / size_of::<Vertex>();
    triangle.into_iter().cycle().take(count).collect()
}

/// Indices that draw one triangle, repeated over a whole index buffer.
fn indices() -> Vec<u16> {
    (0..3).cycle().take(INDEX_BYTES as usize / 2).collect()
}

/// Drive the fixed-function pipeline so a draw shows the vertex diffuse colour.
fn arm_diffuse(h: &Harness) {
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), D3D_OK, "lighting");
    assert_eq!(h.clear_texture(0), D3D_OK, "no texture");
    h.select_diffuse_stage(0);
    assert_eq!(h.set_fvf(FVF), D3D_OK, "SetFVF");
}

/// A vertex and an index buffer that draw a triangle of `color`.
fn buffers(h: &Harness, usage: u32, pool: u32, color: u32) -> (VertexBuffer<'_>, IndexBuffer<'_>) {
    let vertices = h.create_vertex_buffer(VERTEX_BYTES, usage, FVF, pool);
    vertices.lock(0, 0, 0).write(&triangles(color));
    let indices_buffer = h.create_index_buffer(INDEX_BYTES, usage, D3DFMT_INDEX16, pool);
    indices_buffer.lock(0, 0, 0).write(&indices());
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
fn check_released_buffers_keep_drawing(usage: u32, pool: u32, before: &Before) {
    let h = Harness::new();
    arm_diffuse(&h);
    // Bound in place of the drawn pair, since a bound buffer outlives its release.
    let bound = buffers(&h, usage, pool, RED);
    for round in 0..ROUNDS {
        let mut replacements = Vec::new();
        h.render_once(BLUE, |_| {
            let drawn = buffers(&h, usage, pool, GREEN);
            draw(&h, &drawn);
            assert_eq!(h.set_stream_source(0, &bound.0, 0, stride()), D3D_OK);
            assert_eq!(h.set_indices(&bound.1), D3D_OK, "SetIndices");
            match before {
                Before::Nothing => {}
                Before::OpenLock => {
                    let mut vertices = drawn.0.lock(0, 0, 0);
                    vertices.write(&triangles(RED));
                    core::mem::forget(vertices);
                    core::mem::forget(drawn.1.lock(0, 0, 0));
                }
                Before::DiscardRefill => {
                    drawn.0.lock(0, 0, D3DLOCK_DISCARD).write(&triangles(RED));
                    drawn.1.lock(0, 0, D3DLOCK_DISCARD).write(&indices());
                }
            }
            drop(drawn);
            replacements.extend((0..REPLACEMENTS).map(|_| buffers(&h, usage, pool, RED)));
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
    check_released_buffers_keep_drawing(0, D3DPOOL_MANAGED, &Before::Nothing);
}

/// The same for a static default-pool buffer, which is uploaded the same way.
#[test]
fn a_static_default_buffer_released_before_its_upload_runs_keeps_its_draw() {
    check_released_buffers_keep_drawing(0, D3DPOOL_DEFAULT, &Before::Nothing);
}

/// The writes of a lock that never ends reach no draw, and the draw before it stays.
#[test]
fn a_managed_buffer_released_while_locked_keeps_its_draw() {
    check_released_buffers_keep_drawing(0, D3DPOOL_MANAGED, &Before::OpenLock);
}

/// A dynamic buffer, whose own memory the GPU reads in place.
#[test]
fn a_dynamic_buffer_released_after_its_draw_keeps_it() {
    check_released_buffers_keep_drawing(
        D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
        D3DPOOL_DEFAULT,
        &Before::Nothing,
    );
}

/// The same with the memory the draw reads already replaced by a rename.
#[test]
fn a_dynamic_buffer_released_after_a_discard_rename_keeps_its_draw() {
    check_released_buffers_keep_drawing(
        D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
        D3DPOOL_DEFAULT,
        &Before::DiscardRefill,
    );
}

/// Under `buffer.drawTimeUpload` the draw, not `Unlock`, makes the copy its upload reads.
#[test]
fn a_released_buffer_keeps_its_draw_under_draw_time_upload() {
    if running_as(DRAW_TIME_UPLOAD_CHILD_NAME) {
        check_released_buffers_keep_drawing(0, D3DPOOL_MANAGED, &Before::Nothing);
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
    let h = Harness::create(&HarnessConfig {
        behavior_flags: D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED,
        ..HarnessConfig::default()
    });
    arm_diffuse(&h);
    let shared = h.shared();
    let bound = buffers(&h, 0, D3DPOOL_MANAGED, RED);
    for round in 0..ROUNDS {
        let mut replacements = Vec::new();
        h.render_once(BLUE, |_| {
            let drawn = buffers(&h, 0, D3DPOOL_MANAGED, GREEN);
            draw(&h, &drawn);
            assert_eq!(h.set_stream_source(0, &bound.0, 0, stride()), D3D_OK);
            let released = shared.hand_over_vertex_buffer(drawn.0);
            std::thread::scope(|scope| {
                let worker = spawn_scoped(scope, move || drop(released));
                replacements
                    .extend((0..REPLACEMENTS).map(|_| buffers(&h, 0, D3DPOOL_MANAGED, RED)));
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
