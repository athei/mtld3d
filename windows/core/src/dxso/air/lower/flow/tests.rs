//! What the buffers of the flow control lowering hold between two shaders.

use crate::dxso::{
    VariantKey,
    air::{AirError, Emitter},
    parse,
};

/// `ps_3_0` up to a `break` in an open loop.
///
/// `if b0`, `rep i0`, `mov r0, c0`, `breakc_ne r0, c0`, `break`.
const CUT_OFF: [u32; 13] = [
    0xFFFF_0300,
    0x0100_0028,
    0xE0E4_0800,
    0x0100_0026,
    0xF0E4_0000,
    0x0200_0001,
    0x800F_0000,
    0xA0E4_0000,
    0x0205_002D,
    0x8000_0000,
    0xA000_0000,
    0x0000_002C,
    0x0000_FFFF,
];

/// `ps_3_0` with `mov oC0, c0`.
const PLAIN: [u32; 5] = [
    0xFFFF_0300,
    0x0200_0001,
    0x800F_0800,
    0xA0E4_0000,
    0x0000_FFFF,
];

#[test]
fn a_refused_shader_leaves_nothing_for_the_next() {
    let [cut_off, plain] = [&CUT_OFF[..], &PLAIN].map(|tokens| parse(tokens).expect("a program"));
    let mut emitter = Emitter::new();
    let result = emitter.pixel(&cut_off, VariantKey::default());
    assert_eq!(
        result.err(),
        Some(AirError::Unsupported("a block without its end"))
    );
    let flow = &emitter.flow;
    let left = [
        flow.frames.len(),
        flow.changes.len(),
        flow.loop_lanes.len(),
        flow.exits.len(),
    ];
    assert!(left.iter().all(|&len| len > 0), "{left:?}");
    assert!(flow.steps > 0 && !flow.is_live);

    let after = emitter.pixel(&plain, VariantKey::default());
    let after = after.expect("AIR").bytes().to_vec();
    let mut fresh = Emitter::new();
    let first = fresh.pixel(&plain, VariantKey::default()).expect("AIR");
    assert!(first.bytes() == after);
    let flow = &emitter.flow;
    assert!(flow.frames.is_empty() && flow.changes.is_empty());
    assert!(flow.loop_lanes.is_empty() && flow.exits.is_empty());
    assert_eq!((flow.steps, flow.is_live), (1, true));
}
