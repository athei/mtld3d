//! Small dynamic index buffers, which the GPU reads in place and which share pages.
//!
//! Each buffer draws a triangle in a cell of its own, and every cell has a green and a red
//! triangle to choose from. A draw that read another buffer's indices, or its own buffer's after
//! they were replaced, shows the wrong colour or fills the wrong cell.
//!
//! The buffers share pages under Wine, where `win32/shared_index_pages.rs` runs these checks, and
//! in a native host's `Lock` memory, where `native/shared_index_pages.rs` does. A native process
//! without such memory runs none: each buffer has 16 KiB there, and the thousands created here
//! fill the page-box pool other tests of the process need room in.

use mtld3d_tests::{Harness, IndexBuffer, Vertex, VertexBuffer};
use mtld3d_types::{
    D3D_OK, D3DFMT_A8R8G8B8, D3DFMT_INDEX16, D3DFVF_DIFFUSE, D3DFVF_XYZ, D3DLOCK_DISCARD,
    D3DLOCK_NOOVERWRITE, D3DLOCK_READONLY, D3DPOOL_DEFAULT, D3DPOOL_MANAGED, D3DPOOL_SYSTEMMEM,
    D3DPT_TRIANGLELIST, D3DRS_LIGHTING, D3DUSAGE_DYNAMIC, D3DUSAGE_WRITEONLY,
};

use super::{
    device::{await_logged_lines, logged_lines},
    multi_device::{multithreaded_device, released_to_zero},
};

const FVF: u32 = D3DFVF_XYZ | D3DFVF_DIFFUSE;
const BLUE: u32 = 0xFF00_00FF;
const GREEN: u32 = 0xFF00_FF00;
const RED: u32 = 0xFFFF_0000;

/// Cells to a row and to a column of the 640x480 target.
const SIDE: u16 = 8;
/// The cells, and as many buffers of [`INDICES`] indices as fill one page.
const CELLS: u16 = SIDE * SIDE;
/// Indices of a buffer: 180 bytes, the size most of a game's rain drops have.
const INDICES: usize = 90;
/// Triangles that take twice a buffer's indices.
const TWICE: u32 = 60;
/// Triangles that end past the shared page from any slot but its first, and take less than a page.
const FAR: u32 = 2_700;
/// Rounds of the tests that give buffers up, so memory of earlier rounds serves again.
const ROUNDS: usize = 8;

/// Indices of the buffer whose draws keep the GPU busy.
const LOAD_INDICES: u32 = 1_000_002;
/// Draws of it ahead of the draws a test looks at.
const LOAD_DRAWS: usize = 200;

/// How the program gives up what a queued draw still reads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GiveUp {
    /// The last `Release` of the buffer.
    Release,
    /// A `D3DLOCK_DISCARD` refill, which renames the buffer.
    Discard,
    /// A refill under `D3DLOCK_NOOVERWRITE`, whose promise it breaks: the losing control.
    ///
    /// It writes where the draw reads, so it shows what memory handed on too early would.
    Overwrite,
}

/// Where the draws are when the program gives their buffers up.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Queued {
    /// In the frame being recorded.
    InTheOpenFrame,
    /// Behind a long load in a frame already presented.
    OnTheGpu,
}

/// The device under test with every cell's triangles bound.
struct Grid<'h> {
    h: &'h Harness,
    /// Bound to stream 0 throughout.
    _vertices: VertexBuffer<'h>,
    /// Zeros: triangles without an area, which cost the GPU time and draw nothing.
    load: IndexBuffer<'h>,
}

impl<'h> Grid<'h> {
    fn new(h: &'h Harness) -> Self {
        let stride = u32::try_from(size_of::<Vertex>()).expect("vertex stride fits u32");
        let vertices: Vec<Vertex> = (0..CELLS).flat_map(cell_vertices).collect();
        let length = stride * u32::try_from(vertices.len()).expect("a few hundred");
        let buffer = h.create_vertex_buffer(length, 0, FVF, D3DPOOL_MANAGED);
        buffer.lock(0, 0, 0).write(&vertices);
        assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), D3D_OK, "lighting");
        assert_eq!(h.clear_texture(0), D3D_OK, "no texture");
        h.select_diffuse_stage(0);
        assert_eq!(h.set_fvf(FVF), D3D_OK, "SetFVF");
        assert_eq!(h.set_stream_source(0, &buffer, 0, stride), D3D_OK);
        let load = h.create_index_buffer(LOAD_INDICES * 2, 0, D3DFMT_INDEX16, D3DPOOL_MANAGED);
        load.lock(0, 0, 0).write(&vec![0u16; LOAD_INDICES as usize]);
        Self {
            h,
            _vertices: buffer,
            load,
        }
    }

    /// A buffer as the create leaves it.
    fn unwritten_buffer(&self) -> IndexBuffer<'h> {
        self.h.create_index_buffer(
            u32::try_from(INDICES * size_of::<u16>()).expect("small"),
            D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
            D3DFMT_INDEX16,
            D3DPOOL_DEFAULT,
        )
    }

    /// A buffer that draws `cell` in `color`.
    fn buffer(&self, cell: u16, color: u32) -> IndexBuffer<'h> {
        let buffer = self.unwritten_buffer();
        fill(&buffer, D3DLOCK_DISCARD, cell, color);
        buffer
    }

    /// One buffer for each cell, all of `color`.
    fn buffers(&self, color: u32) -> Vec<IndexBuffer<'h>> {
        (0..CELLS).map(|cell| self.buffer(cell, color)).collect()
    }

    /// Draw the first `triangles` triangles of `buffer`.
    fn draw(&self, buffer: &IndexBuffer<'_>, triangles: u32) {
        assert_eq!(self.h.set_indices(buffer), D3D_OK, "SetIndices");
        assert_eq!(
            self.h.draw_indexed_primitive(
                D3DPT_TRIANGLELIST,
                0,
                0,
                6 * u32::from(CELLS),
                0,
                triangles
            ),
            D3D_OK,
            "DrawIndexedPrimitive"
        );
    }

    /// The colour in the middle of each cell of the frame drawn last.
    fn colors(&self) -> Vec<u32> {
        let target = self.h.render_target(0);
        let copy =
            self.h
                .create_offscreen_plain_surface(640, 480, D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM);
        assert_eq!(self.h.get_render_target_data_hr(&target, &copy), D3D_OK);
        let locked = copy.lock_rect(D3DLOCK_READONLY);
        let pitch = usize::try_from(locked.pitch()).expect("a pitch is positive") / 4;
        let texels = locked.as_u32(pitch * 480);
        (0..usize::from(CELLS))
            .map(|cell| {
                let (row, column) = (cell / usize::from(SIDE), cell % usize::from(SIDE));
                texels[(row * 60 + 35) * pitch + column * 80 + 40]
            })
            .collect()
    }
}

/// The green and then the red triangle of `cell`.
fn cell_vertices(cell: u16) -> [Vertex; 6] {
    const CORNERS: [(f32, f32); 3] = [(0.5, 0.0), (1.0, 1.0), (0.0, 1.0)];
    let (column, row) = (f32::from(cell % SIDE), f32::from(cell / SIDE));
    core::array::from_fn(|index| {
        let (right, down) = CORNERS[index % 3];
        Vertex {
            x: (column + right - 4.0) * 0.25,
            y: (4.0 - row - down) * 0.25,
            z: 0.5,
            color: if index < 3 { GREEN } else { RED },
        }
    })
}

/// `count` indices that draw `cell` in `color` over and over.
fn indices(cell: u16, color: u32, count: usize) -> Vec<u16> {
    let first = cell * 6 + if color == RED { 3 } else { 0 };
    (first..first + 3).cycle().take(count).collect()
}

/// Write a whole buffer under a `Lock` with `flags`.
fn fill(buffer: &IndexBuffer<'_>, flags: u32, cell: u16, color: u32) {
    buffer
        .lock(0, 0, flags)
        .write(&indices(cell, color, INDICES));
}

/// `color` in the cells `drawn` names and the clear colour in the others.
fn only(color: u32, drawn: impl Fn(u16) -> bool) -> Vec<u32> {
    (0..CELLS)
        .map(|cell| if drawn(cell) { color } else { BLUE })
        .collect()
}

/// Buffers of one page with different contents each draw their own in one frame.
///
/// # Panics
///
/// Panics when a call fails or a cell shows another buffer's triangle.
pub fn check_every_buffer_draws_its_own_indices(h: &Harness) {
    let grid = Grid::new(h);
    let color = |cell| if cell % 3 == 0 { RED } else { GREEN };
    let buffers: Vec<IndexBuffer<'_>> = (0..CELLS)
        .map(|cell| grid.buffer(cell, color(cell)))
        .collect();
    h.render_once(BLUE, |_| {
        for buffer in buffers.iter().rev() {
            grid.draw(buffer, 1);
        }
    });
    let expected: Vec<u32> = (0..CELLS).map(color).collect();
    assert_eq!(grid.colors(), expected);
}

/// Memory a queued draw reads serves no other buffer until the draw is done.
///
/// Draws every cell green, gives the buffers up while the draws are queued, and creates red ones
/// that would take their memory over. The control run writes red into the drawn buffers instead
/// and has to show it, or the draws were done too early for the others to mean anything.
///
/// # Panics
///
/// Panics when a call fails, a cell is not green, or the control shows no red.
pub fn check_memory_a_queued_draw_reads_is_not_handed_on(h: &Harness) {
    let grid = Grid::new(h);
    for queued in [Queued::InTheOpenFrame, Queued::OnTheGpu] {
        let overwritten = give_up_drawn_buffers(&grid, queued, GiveUp::Overwrite);
        assert!(
            overwritten.contains(&RED),
            "the control overwrote its draws' indices too late"
        );
        for _ in 0..ROUNDS {
            for how in [GiveUp::Release, GiveUp::Discard] {
                assert_eq!(
                    give_up_drawn_buffers(&grid, queued, how),
                    only(GREEN, |_| true)
                );
            }
        }
    }
}

/// The cells of a frame of green draws whose buffers were given up while they were `queued`.
fn give_up_drawn_buffers(grid: &Grid<'_>, queued: Queued, how: GiveUp) -> Vec<u32> {
    let mut drawn = grid.buffers(GREEN);
    let mut kept = Vec::new();
    grid.h.render_once(BLUE, |_| {
        if queued == Queued::OnTheGpu {
            for _ in 0..LOAD_DRAWS {
                grid.draw(&grid.load, LOAD_INDICES / 3);
            }
        }
        for buffer in &drawn {
            grid.draw(buffer, 1);
        }
        if queued == Queued::InTheOpenFrame {
            kept = give_up(grid, core::mem::take(&mut drawn), how);
        }
    });
    if queued == Queued::OnTheGpu {
        kept = give_up(grid, drawn, how);
    }
    let colors = grid.colors();
    drop(kept);
    colors
}

/// Give `drawn` up, then create red buffers that fill two pages; what is still held of both.
fn give_up<'h>(grid: &Grid<'h>, drawn: Vec<IndexBuffer<'h>>, how: GiveUp) -> Vec<IndexBuffer<'h>> {
    let mut kept = match how {
        GiveUp::Release => {
            drop(drawn);
            Vec::new()
        }
        GiveUp::Discard | GiveUp::Overwrite => {
            let flags = if how == GiveUp::Discard {
                D3DLOCK_DISCARD
            } else {
                D3DLOCK_NOOVERWRITE
            };
            for (cell, buffer) in (0..CELLS).zip(&drawn) {
                fill(buffer, flags, cell, RED);
            }
            drawn
        }
    };
    for _ in 0..2 {
        kept.extend(grid.buffers(RED));
    }
    kept
}

/// Renaming every other buffer of a page leaves the ones between them, and every queued draw.
///
/// The first half of the buffers draw their cells. Every other one is refilled for a cell of the
/// second half and drawn again in the same frame.
///
/// # Panics
///
/// Panics when a call fails or a cell shows anything but that.
pub fn check_a_rename_beside_buffers_being_read(h: &Harness) {
    const HALF: u16 = CELLS / 2;
    let grid = Grid::new(h);
    let buffers = grid.buffers(GREEN);
    let drawn = &buffers[..usize::from(HALF)];
    for _ in 0..ROUNDS {
        for (cell, buffer) in (0..HALF).zip(drawn) {
            fill(buffer, D3DLOCK_DISCARD, cell, GREEN);
        }
        h.render_once(BLUE, |_| {
            for buffer in drawn {
                grid.draw(buffer, 1);
            }
            for (cell, buffer) in (0..HALF).zip(drawn).step_by(2) {
                fill(buffer, D3DLOCK_DISCARD, HALF + cell, GREEN);
                grid.draw(buffer, 1);
            }
        });
        assert_eq!(
            grid.colors(),
            only(GREEN, |cell| cell < HALF || cell % 2 == 0)
        );
    }
}

/// A draw that reads past its buffer finds nothing there, and not the next buffer's indices.
///
/// A buffer of a game that draws more than it wrote has a page to itself on a plain
/// implementation, with zeros behind it: triangles without an area.
///
/// # Panics
///
/// Panics when a call fails or a draw reaches a cell of another buffer.
pub fn check_a_draw_past_the_end(h: &Harness) {
    let grid = Grid::new(h);
    let color = |cell| if cell == 0 { GREEN } else { RED };
    let buffers: Vec<IndexBuffer<'_>> = (0..CELLS)
        .map(|cell| grid.buffer(cell, color(cell)))
        .collect();
    h.render_once(BLUE, |_| grid.draw(&buffers[0], TWICE));
    assert_eq!(grid.colors(), only(GREEN, |cell| cell == 0));
    h.render_once(BLUE, |_| {
        for buffer in &buffers {
            grid.draw(buffer, 1);
        }
    });
    let expected: Vec<u32> = (0..CELLS).map(color).collect();
    assert_eq!(grid.colors(), expected);
}

/// A draw past the end of a locked buffer leaves every open pointer addressing the buffer.
///
/// One `Lock` stays open over the first draw past the end, a second one begins after it, and each
/// writes a half of the buffer between draws. Every draw shows what was written before it, whether
/// both, one or none of them is still open, and never a neighbour's indices. Buffers created
/// meanwhile take nothing an open pointer addresses. Last, a `D3DLOCK_DISCARD` renames the buffer
/// under an open pointer, which then writes to nobody.
///
/// # Panics
///
/// Panics when a call fails or a draw shows anything but that.
pub fn check_a_draw_past_the_end_under_locks(h: &Harness) {
    const HALF: usize = INDICES / 2;
    let grid = Grid::new(h);
    let buffers = grid.buffers(RED);
    let buffer = &buffers[1];
    let shows = |cells: [u16; 2], context: &str| {
        for triangles in [TWICE, FAR, TWICE / 2] {
            h.render_once(BLUE, |_| grid.draw(buffer, triangles));
            assert_eq!(
                grid.colors(),
                only(GREEN, |cell| cells.contains(&cell)),
                "{context}, {triangles} triangles"
            );
        }
    };
    let half = |cell| indices(cell, GREEN, HALF);
    let second_half = u32::try_from(HALF * size_of::<u16>()).expect("small");

    fill(buffer, D3DLOCK_NOOVERWRITE, 10, GREEN);
    let mut first = buffer.lock(0, 0, D3DLOCK_NOOVERWRITE);
    shows([10, 10], "one lock open");
    first.write(&half(11));
    shows([11, 10], "written through it after the draw");
    let mut second = buffer.lock(second_half, second_half, D3DLOCK_NOOVERWRITE);
    shows([11, 10], "a second lock open");
    second.write(&half(12));
    first.write(&half(13));
    shows([13, 12], "written through both");
    let others = grid.buffers(RED);
    first.write(&half(14));
    second.write(&half(15));
    h.render_once(BLUE, |_| {
        for other in &others {
            grid.draw(other, 1);
        }
    });
    assert_eq!(grid.colors(), only(RED, |_| true), "buffers created since");
    assert_eq!(first.unlock(), D3D_OK, "the first Unlock");
    shows([14, 15], "one of two unlocked");
    second.write(&half(16));
    assert_eq!(second.unlock(), D3D_OK, "the second Unlock");
    shows([14, 16], "all unlocked");

    let renamed = &buffers[2];
    let mut open = renamed.lock(0, 0, D3DLOCK_NOOVERWRITE);
    h.render_once(BLUE, |_| {
        grid.draw(renamed, FAR);
        fill(renamed, D3DLOCK_DISCARD, 20, GREEN);
        grid.draw(renamed, FAR);
    });
    let colors = grid.colors();
    assert_eq!(colors[2], RED, "the draw ahead of the DISCARD refill");
    assert_eq!(colors[20], GREEN, "the draw behind it");
    open.write(&indices(21, GREEN, INDICES));
    h.render_once(BLUE, |_| grid.draw(renamed, FAR));
    assert_eq!(grid.colors(), only(GREEN, |cell| cell == 20));
    assert_eq!(open.unlock(), D3D_OK, "the last Unlock");
    h.render_once(BLUE, |_| grid.draw(renamed, FAR));
    assert_eq!(grid.colors(), only(GREEN, |cell| cell == 20));
}

/// Buffers held past the end of their device keep their memory beside a new device's buffers.
///
/// # Panics
///
/// Panics when a call fails or a held buffer lost what was written to it.
pub fn check_buffers_held_past_their_device() {
    let (first, (held, locked)) = released_to_zero(|h| {
        let grid = Grid::new(h);
        let mut buffers = grid.buffers(GREEN);
        h.render_once(BLUE, |_| {
            for buffer in &buffers {
                grid.draw(buffer, 1);
            }
        });
        buffers.truncate(9);
        let locked = buffers.pop().expect("nine buffers");
        core::mem::forget(locked.lock(0, 0, D3DLOCK_DISCARD));
        (buffers, locked)
    });
    let second = multithreaded_device(640, 480, first.hwnd());
    let grid = Grid::new(&second);
    let others: Vec<Vec<IndexBuffer<'_>>> = (0..4).map(|_| grid.buffers(RED)).collect();
    drop(locked);
    for (cell, buffer) in (0..CELLS).zip(&held) {
        assert_eq!(
            buffer.lock(0, 0, D3DLOCK_NOOVERWRITE).read::<u16>(INDICES),
            indices(cell, GREEN, INDICES),
            "held buffer {cell}"
        );
        fill(buffer, D3DLOCK_NOOVERWRITE, cell, GREEN);
    }
    drop(held);
    second.render_once(BLUE, |_| {
        for buffer in &others[3] {
            grid.draw(buffer, 1);
        }
    });
    assert_eq!(grid.colors(), only(RED, |_| true));
    drop(others);
    drop(grid);
    assert_eq!(second.release_device(), 0, "the second device is released");
}

/// A write past a buffer's end leaves no small index buffer of the device in a shared page.
///
/// Buffers with pages of their own begin at a page. That is where every one created or renamed
/// after the write begins, and each is then written 4,000 bytes too far, which damages none. The
/// `D3DLOCK_DISCARD`s follow draws of the same frame, as a buffer no draw reads keeps its memory.
///
/// # Panics
///
/// Panics when a call fails, no buffer shares a page ahead of the write, one does after it, or a
/// buffer is damaged.
pub fn check_a_write_past_the_end_ends_the_sharing(h: &Harness) {
    const PAGE: usize = 16 << 10;
    let grid = Grid::new(h);
    let begins_a_page = |buffer: &IndexBuffer<'_>| {
        let lock = buffer.lock(0, 0, D3DLOCK_NOOVERWRITE);
        lock.mapped().addr().is_multiple_of(PAGE)
    };
    let draws = |buffers: &[IndexBuffer<'_>], color| {
        h.render_once(BLUE, |_| {
            for buffer in buffers {
                grid.draw(buffer, 1);
            }
        });
        assert_eq!(grid.colors(), only(color, |_| true));
    };
    let first = grid.buffers(GREEN);
    assert!(!first.iter().all(begins_a_page), "no buffer shares a page");
    first[0]
        .lock(0, 0, D3DLOCK_NOOVERWRITE)
        .write(&indices(0, GREEN, INDICES + 9));

    let created: Vec<IndexBuffer<'_>> = (0..CELLS).map(|_| grid.unwritten_buffer()).collect();
    assert!(
        created.iter().all(begins_a_page),
        "a buffer created after the write shares a page"
    );
    draws(&first, GREEN);
    for (buffers, color) in [(&created, RED), (&first, GREEN)] {
        h.render_once(BLUE, |_| {
            for buffer in buffers {
                grid.draw(buffer, 1);
            }
            for (cell, buffer) in (0..CELLS).zip(buffers) {
                fill(buffer, D3DLOCK_DISCARD, cell, color);
            }
        });
        assert!(
            buffers.iter().all(begins_a_page),
            "a buffer renamed after the write shares a page"
        );
    }
    for (buffers, color) in [(&created, RED), (&first, GREEN)] {
        for (cell, buffer) in (0..CELLS).zip(buffers) {
            buffer
                .lock(0, 0, D3DLOCK_NOOVERWRITE)
                .write(&indices(cell, color, INDICES + 2_000));
        }
    }
    draws(&created, RED);
    draws(&first, GREEN);
}

/// A write past a buffer's end is named once in the log, and the buffer then stands alone.
///
/// For a process with a log of its own. Two buffers are written a few indices too far, which
/// damages none. Then a `D3DLOCK_DISCARD` renames the first and after it the others, which would
/// put them behind it in one page, and it is written 4,000 bytes too far.
///
/// # Panics
///
/// Panics when a call fails, a buffer is damaged, or the log has not exactly one line.
pub fn check_a_write_past_the_end(h: &Harness) {
    const REPORT: &str = "wrote past the end of a dynamic index buffer";
    let grid = Grid::new(h);
    let buffers = grid.buffers(GREEN);
    let write = |cell: u16, flags, count| {
        let mut lock = buffers[usize::from(cell)].lock(0, 0, flags);
        lock.write(&indices(cell, GREEN, count));
        assert_eq!(lock.unlock(), D3D_OK, "Unlock");
    };
    write(5, D3DLOCK_NOOVERWRITE, INDICES + 9);
    write(6, D3DLOCK_NOOVERWRITE, INDICES + 9);
    assert_eq!(await_logged_lines(REPORT, 1).len(), 1);
    let draw_all = || {
        for buffer in &buffers {
            grid.draw(buffer, 1);
        }
    };
    h.render_once(BLUE, |_| {
        draw_all();
        write(5, D3DLOCK_DISCARD, INDICES);
        for cell in (0..CELLS).filter(|cell| *cell != 5) {
            write(cell, D3DLOCK_DISCARD, INDICES);
        }
    });
    write(5, D3DLOCK_NOOVERWRITE, INDICES + 2_000);
    h.render_once(BLUE, |_| draw_all());
    assert_eq!(grid.colors(), only(GREEN, |_| true));
    assert_eq!(logged_lines(REPORT).len(), 1);
}
