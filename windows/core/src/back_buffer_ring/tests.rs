use std::collections::VecDeque;

use mtld3d_shared::MetalHandle;

use super::{BackBufferRing, BackBufferTextures};

fn ring(buffers: &[u32]) -> BackBufferRing<u32> {
    BackBufferRing::new(buffers.iter().copied().collect::<VecDeque<_>>())
}

fn order(ring: &BackBufferRing<u32>) -> Vec<u32> {
    ring.iter().copied().collect()
}

#[test]
fn present_moves_back_buffer_zero_to_the_front_and_every_other_down_one() {
    let mut chain = ring(&[0, 1, 2, 3]);
    assert_eq!(
        chain.front(),
        Some(&3),
        "the front buffer is the last entry"
    );
    chain.rotate();
    assert_eq!(order(&chain), [1, 2, 3, 0], "after one present");
    assert_eq!(chain.get(0), Some(&1), "back buffer 1 is back buffer 0 now");
    assert_eq!(
        chain.front(),
        Some(&0),
        "the presented buffer is the front buffer"
    );
    chain.rotate();
    chain.rotate();
    chain.rotate();
    assert_eq!(order(&chain), [0, 1, 2, 3], "a full turn of four presents");
}

#[test]
fn a_chain_of_one_buffer_has_no_front_buffer_and_does_not_move() {
    let mut chain = ring(&[7]);
    assert_eq!(chain.front(), None, "one buffer is no front buffer");
    chain.rotate();
    assert_eq!(order(&chain), [7], "nothing moves");
}

#[test]
fn indices_past_the_back_buffers_reach_the_front_buffer_and_then_nothing() {
    let mut chain = ring(&[0, 1]);
    assert_eq!(
        chain.get(1),
        Some(&1),
        "the front buffer of a one-back-buffer chain"
    );
    assert_eq!(chain.get(2), None, "past the ring");
    if let Some(slot) = chain.get_mut(0) {
        *slot = 9;
    }
    assert_eq!(order(&chain), [9, 1], "updated in place");
    assert_eq!(chain.len(), 2, "two buffers");
    assert!(ring(&[]).is_empty(), "a ring before any buffer is made");
}

fn textures(base: u64, multisampled: bool) -> BackBufferTextures {
    let handle = |offset: u64| {
        if offset >= 2 && !multisampled {
            MetalHandle::NULL
        } else {
            // SAFETY: the value is an opaque test identity; nothing dereferences it.
            unsafe { MetalHandle::new(base + offset) }
        }
    };
    BackBufferTextures {
        color: handle(0),
        srgb: handle(1),
        msaa: handle(2),
        msaa_srgb: handle(3),
    }
}

#[test]
fn the_destroy_list_names_every_twin_before_the_textures_and_skips_null() {
    let chain = BackBufferRing::new(VecDeque::from([
        textures(0x10, false),
        textures(0x20, false),
    ]));
    assert_eq!(chain.handles(), [0x11, 0x21, 0x10, 0x20], "single-sampled");
    let chain = BackBufferRing::new(VecDeque::from([textures(0x10, true), textures(0x20, true)]));
    assert_eq!(
        chain.handles(),
        [0x11, 0x13, 0x21, 0x23, 0x12, 0x10, 0x22, 0x20],
        "multisampled: twins of both buffers, then each companion and texture"
    );
}
