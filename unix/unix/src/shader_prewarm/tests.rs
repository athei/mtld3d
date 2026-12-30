use std::sync::Arc;

use mtld3d_core::dxso::VariantKey;

use super::*;

/// `mov oC0, c<register>` in `ps_2_0`, drawn with the alpha comparison `alpha_func`.
fn pixel(register: u32, alpha_func: u8) -> CacheEntry {
    CacheEntry::new(ShaderInput::Pixel {
        program: Arc::from([
            0xFFFF_0200,
            0x0200_0001,
            0x800F_0800,
            0xA0E4_0000 | register,
            0x0000_FFFF,
        ]),
        variant: VariantKey {
            alpha_func,
            ..VariantKey::DEFAULT
        },
    })
    .expect("a pixel program")
}

fn shader<'a>(entry: &'a CacheEntry, msl: &str) -> EmittedShader<'a> {
    EmittedShader {
        entry,
        msl: msl.to_owned(),
    }
}

/// Shaders that emit one body are built by the first of them; each other body gets its own build.
#[test]
fn shaders_of_one_body_share_its_first_shaders_build() {
    let entry = pixel(0, 0);
    let shaders = ["body a", "body b", "body a", "body a"].map(|msl| shader(&entry, msl));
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

/// A record whose program the parser refuses costs its own library, not another's.
#[test]
fn a_record_that_does_not_emit_is_left_out() {
    let refused = CacheEntry::new(ShaderInput::Pixel {
        program: Arc::from([0xFFFF_0200, 0x0000_DEAD, 0x0000_FFFF]),
        variant: VariantKey::DEFAULT,
    })
    .expect("a framed program");
    let entries = [pixel(0, 0), refused, pixel(1, 0)];
    let emitted = startup_work::map(&entries, &AtomicBool::new(false), emit);
    assert_eq!(emitted.len(), 3);
    let mut perf = mtld3d_core::perf::compilation::CompilationPerf::new();
    let ready = keep_emitted(MetalHandle::NULL, &entries, emitted, &mut perf);
    let keys: Vec<u64> = ready.iter().map(|shader| shader.entry.key()).collect();
    assert_eq!(keys, [entries[0].key(), entries[2].key()]);
    assert_ne!(ready[0].msl, ready[1].msl);
}
