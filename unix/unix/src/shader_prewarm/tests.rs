use mtld3d_core::{shader_cache::CacheEntry, shader_key::CachedKind};

use super::*;

fn entry(kind: CachedKind, key: u64, msl: &str) -> CacheEntry {
    CacheEntry::new(kind, key, msl.to_owned(), None)
}

/// Shaders that emit one body are built by the first of them; each other body gets its own build.
#[test]
fn shaders_of_one_body_share_its_first_shaders_build() {
    let entries = [
        entry(CachedKind::Sm2Ps, 1, "body a"),
        entry(CachedKind::Sm2Vs, 2, "body b"),
        entry(CachedKind::Sm2Ps, 3, "body a"),
        entry(CachedKind::Sm2Ps, 4, "body a"),
    ];
    let shaders: Vec<&CacheEntry> = entries.iter().collect();
    let shared = SharedBodies::of(&shaders);
    assert_eq!(
        shared.builders,
        vec![(0, BodyId::of_msl("body a")), (1, BodyId::of_msl("body b"))]
    );
    assert_eq!(shared.body_of, vec![0, 1, 0, 0]);
}

/// No shaders, no bodies.
#[test]
fn no_shaders_build_no_body() {
    let shared = SharedBodies::of(&[]);
    assert_eq!(shared.builders, Vec::new());
    assert_eq!(shared.body_of, Vec::<usize>::new());
}
