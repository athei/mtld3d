//! The back-buffer chain test that needs a `WM_SIZE` automatic resize.

use mtld3d_tests::{assert_pixel_eq, os::HarnessWin32};
use mtld3d_types::D3D_OK;

use crate::back_buffer_chain::{GREEN, colour, discard_chain};

/// A render target bound to index 2 draws into that index after an automatic resize.
///
/// A `WM_SIZE` replaces every buffer of the chain at the new size. The binding
/// saved before it names index 2's new texture, so a clear after the resize
/// lands there, and the next `Present` moves it to index 1.
#[test]
fn a_render_target_bound_to_index_two_draws_after_an_automatic_resize() {
    const WM_SIZE: u32 = 0x0005;
    let h = discard_chain(3);
    let index_two = h.back_buffer(2);
    assert_eq!(h.set_render_target(0, &index_two), D3D_OK, "bind index 2");
    // The client size the WM_SIZE announces, as lparam's high and low words.
    let (width, height): (isize, isize) = (320, 240);
    let _ = h.send_window_message(WM_SIZE, 0, (height << 16) | width);
    let (hr, desc) = index_two.desc();
    assert_eq!(hr, D3D_OK);
    assert_eq!((desc.width, desc.height), (320, 240), "the resize took");
    assert_eq!(h.clear_target(GREEN), D3D_OK, "clear after the resize");
    assert_pixel_eq(colour(&h, &index_two), GREEN, "index 2 takes the clear");
    assert_eq!(h.present(), D3D_OK, "present");
    assert_pixel_eq(
        colour(&h, &h.back_buffer(1)),
        GREEN,
        "the clear moved to index 1",
    );
}
