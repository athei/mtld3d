//! The lock lifetime test that needs `GetDC` on a sibling subresource.

use mtld3d_tests::Harness;
use mtld3d_types::{D3D_OK, D3DERR_INVALIDCALL, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED};

/// `ReleaseDC` is accepted only on the subresource whose `GetDC` returned the handle.
///
/// A device context belongs to one level of one face. Releasing it through a
/// sibling's surface is refused and leaves the context held, so the owner's
/// own `ReleaseDC` still writes back what GDI drew.
#[test]
fn release_dc_on_a_sibling_subresource_is_refused() {
    let h = Harness::new();
    let tex = h.create_texture(8, 8, 2, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    let (level0, level1) = (tex.surface_level(0), tex.surface_level(1));
    let dc = level0.dc();
    assert_eq!(
        level1.release_dc_of(&dc),
        D3DERR_INVALIDCALL,
        "a sibling level does not hold the DC"
    );
    assert_eq!(dc.release(), D3D_OK, "the level that holds it releases it");

    let cube = h.create_cube_texture_owned(8, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    let (face0, face1) = (cube.surface(0, 0), cube.surface(1, 0));
    let dc = face0.dc();
    assert_eq!(
        face1.release_dc_of(&dc),
        D3DERR_INVALIDCALL,
        "a sibling face does not hold the DC"
    );
    assert_eq!(dc.release(), D3D_OK, "the face that holds it releases it");
}
