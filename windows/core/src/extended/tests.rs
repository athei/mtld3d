use mtld3d_types::{
    D3D_OK, D3DERR_DEVICELOST, D3DERR_INVALIDCALL, D3DERR_NOTAVAILABLE, D3DERR_OUTOFVIDEOMEMORY,
    D3DPOOL_DEFAULT, D3DPOOL_MANAGED, D3DPOOL_SCRATCH, D3DPOOL_SYSTEMMEM, D3DPRESENT_DONOTWAIT,
    D3DPRESENT_FORCEIMMEDIATE, D3DUSAGE_DEPTHSTENCIL, D3DUSAGE_RENDERTARGET,
    D3DUSAGE_RESTRICT_SHARED_RESOURCE, D3DUSAGE_RESTRICT_SHARED_RESOURCE_DRIVER,
    D3DUSAGE_RESTRICTED_CONTENT, E_NOTIMPL, E_OUTOFMEMORY,
};

use super::*;

fn refusal(verdict: &SharedHandleVerdict) -> &SharedRefusal {
    match verdict {
        SharedHandleVerdict::Refuse(refusal) => refusal,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_null_shared_handle_changes_nothing_on_either_device() {
    for extended in [false, true] {
        for pool in [
            D3DPOOL_DEFAULT,
            D3DPOOL_MANAGED,
            D3DPOOL_SYSTEMMEM,
            D3DPOOL_SCRATCH,
        ] {
            assert_eq!(
                shared_handle_verdict(&CreateKind::Texture { levels: 1 }, pool, false, extended),
                SharedHandleVerdict::Proceed
            );
        }
    }
}

#[test]
fn a_plain_device_refuses_every_shared_handle_with_e_notimpl() {
    let kinds = [
        CreateKind::Texture { levels: 1 },
        CreateKind::CubeTexture,
        CreateKind::VolumeTexture,
        CreateKind::VertexBuffer,
        CreateKind::IndexBuffer,
        CreateKind::RenderTarget,
        CreateKind::DepthStencil,
        CreateKind::OffscreenPlain,
    ];
    for kind in &kinds {
        for pool in [D3DPOOL_DEFAULT, D3DPOOL_SYSTEMMEM] {
            let verdict = shared_handle_verdict(kind, pool, true, false);
            assert_eq!(refusal(&verdict), &SharedRefusal::PlainDevice);
            assert_eq!(refusal(&verdict).hresult(), E_NOTIMPL);
        }
    }
}

#[test]
fn an_extended_device_takes_user_memory_for_one_level_system_memory_textures_and_plains() {
    assert_eq!(
        shared_handle_verdict(
            &CreateKind::Texture { levels: 1 },
            D3DPOOL_SYSTEMMEM,
            true,
            true
        ),
        SharedHandleVerdict::UserMemory
    );
    assert_eq!(
        shared_handle_verdict(&CreateKind::OffscreenPlain, D3DPOOL_SYSTEMMEM, true, true),
        SharedHandleVerdict::UserMemory
    );
}

#[test]
fn user_memory_outside_its_one_shape_is_an_invalid_call() {
    for levels in [0, 2] {
        let verdict = shared_handle_verdict(
            &CreateKind::Texture { levels },
            D3DPOOL_SYSTEMMEM,
            true,
            true,
        );
        assert_eq!(
            refusal(&verdict).hresult(),
            D3DERR_INVALIDCALL,
            "levels {levels}"
        );
    }
    for kind in [CreateKind::CubeTexture, CreateKind::VolumeTexture] {
        let verdict = shared_handle_verdict(&kind, D3DPOOL_SYSTEMMEM, true, true);
        assert_eq!(refusal(&verdict).hresult(), D3DERR_INVALIDCALL, "{kind:?}");
    }
    for kind in [
        CreateKind::Texture { levels: 1 },
        CreateKind::OffscreenPlain,
    ] {
        let verdict = shared_handle_verdict(&kind, D3DPOOL_SCRATCH, true, true);
        assert_eq!(refusal(&verdict).hresult(), D3DERR_INVALIDCALL, "{kind:?}");
    }
}

#[test]
fn buffers_outside_the_default_pool_take_no_user_memory() {
    for kind in [CreateKind::VertexBuffer, CreateKind::IndexBuffer] {
        let verdict = shared_handle_verdict(&kind, D3DPOOL_SYSTEMMEM, true, true);
        assert_eq!(refusal(&verdict), &SharedRefusal::BufferUserMemory);
        assert_eq!(refusal(&verdict).hresult(), D3DERR_NOTAVAILABLE);
    }
}

/// Every kind of resource, the 2D texture with each kind of `Levels` argument.
const ALL_KINDS: [CreateKind; 10] = [
    CreateKind::Texture { levels: 0 },
    CreateKind::Texture { levels: 1 },
    CreateKind::Texture { levels: 4 },
    CreateKind::CubeTexture,
    CreateKind::VolumeTexture,
    CreateKind::VertexBuffer,
    CreateKind::IndexBuffer,
    CreateKind::RenderTarget,
    CreateKind::DepthStencil,
    CreateKind::OffscreenPlain,
];

/// The kinds no runtime of the process shares.
const UNSHARED_KINDS: [CreateKind; 6] = [
    CreateKind::CubeTexture,
    CreateKind::VolumeTexture,
    CreateKind::VertexBuffer,
    CreateKind::IndexBuffer,
    CreateKind::RenderTarget,
    CreateKind::DepthStencil,
];

#[test]
fn every_kind_of_default_pool_resource_reads_its_shared_handle_slot() {
    for kind in &ALL_KINDS {
        assert_eq!(
            shared_handle_verdict(kind, D3DPOOL_DEFAULT, true, true),
            SharedHandleVerdict::Shared,
            "{kind:?}"
        );
    }
}

#[test]
fn a_texture_or_plain_surface_exports_on_a_null_slot_and_opens_a_handle() {
    for kind in [
        CreateKind::Texture { levels: 0 },
        CreateKind::Texture { levels: 1 },
        CreateKind::OffscreenPlain,
    ] {
        assert_eq!(
            default_pool_share(&kind, 0),
            DefaultPoolShare::Export,
            "{kind:?}"
        );
        assert_eq!(
            default_pool_share(&kind, 0x4000_0042),
            DefaultPoolShare::Open,
            "{kind:?}"
        );
    }
}

#[test]
fn every_other_kind_creates_unshared_on_a_null_slot_and_refuses_an_open() {
    for kind in &UNSHARED_KINDS {
        assert_eq!(
            default_pool_share(kind, 0),
            DefaultPoolShare::Unshared,
            "{kind:?}"
        );
        let DefaultPoolShare::Refuse(refusal) = default_pool_share(kind, 0x4000_0042) else {
            panic!("{kind:?}: an open is refused");
        };
        assert_eq!(refusal, SharedRefusal::SharedResource, "{kind:?}");
        assert_eq!(refusal.hresult(), D3DERR_NOTAVAILABLE);
        assert_ne!(refusal.reason(), "");
    }
}

#[test]
fn the_ex_surface_creates_take_only_the_restriction_usages() {
    assert!(ex_create_usage_valid(0, false));
    assert!(ex_create_usage_valid(D3DUSAGE_RESTRICTED_CONTENT, false));
    assert!(!ex_create_usage_valid(D3DUSAGE_RENDERTARGET, false));
    assert!(!ex_create_usage_valid(D3DUSAGE_DEPTHSTENCIL, false));
    for restriction in [
        D3DUSAGE_RESTRICT_SHARED_RESOURCE,
        D3DUSAGE_RESTRICT_SHARED_RESOURCE_DRIVER,
    ] {
        assert!(!ex_create_usage_valid(restriction, false));
        assert!(ex_create_usage_valid(restriction, true));
    }
}

#[test]
fn reset_ex_names_a_mode_exactly_when_fullscreen_and_at_the_back_buffer_size() {
    assert!(reset_ex_mode_valid(true, None, (400, 300)));
    assert!(!reset_ex_mode_valid(true, Some((400, 300)), (400, 300)));
    assert!(!reset_ex_mode_valid(false, None, (800, 600)));
    assert!(reset_ex_mode_valid(false, Some((800, 600)), (800, 600)));
    assert!(!reset_ex_mode_valid(false, Some((800, 600)), (799, 600)));
    assert!(!reset_ex_mode_valid(false, Some((800, 600)), (800, 599)));
    assert!(!reset_ex_mode_valid(false, Some((0, 0)), (800, 600)));
}

#[test]
fn frame_latency_defaults_to_three_and_stops_at_thirty() {
    assert_eq!(frame_latency(0), Some(DEFAULT_FRAME_LATENCY));
    assert_eq!(frame_latency(1), Some(1));
    assert_eq!(frame_latency(MAX_FRAME_LATENCY), Some(30));
    assert_eq!(frame_latency(MAX_FRAME_LATENCY + 1), None);
}

#[test]
fn present_flags_are_named_bit_by_bit() {
    let flags = D3DPRESENT_DONOTWAIT | D3DPRESENT_FORCEIMMEDIATE | 0x8000;
    let bits: Vec<u32> = present_flag_bits(flags).collect();
    assert_eq!(
        bits,
        [D3DPRESENT_DONOTWAIT, D3DPRESENT_FORCEIMMEDIATE, 0x8000]
    );
    assert_eq!(
        present_flag_name(D3DPRESENT_DONOTWAIT),
        "D3DPRESENT_DONOTWAIT"
    );
    assert_eq!(
        present_flag_name(D3DPRESENT_FORCEIMMEDIATE),
        "D3DPRESENT_FORCEIMMEDIATE"
    );
    assert_eq!(present_flag_name(0x8000), "an unknown D3DPRESENT flag");
    assert_eq!(present_flag_bits(0).count(), 0);
}

#[test]
fn packed_rows_are_texels_or_blocks_without_padding() {
    // L8, 33 wide: 33 bytes a row, where the lock pitch rounds to 36.
    let l8 = PackedRows::of_level(33, 33, 1, (1, 1, 1));
    assert_eq!(
        l8,
        PackedRows {
            row_bytes: 33,
            rows: 33
        }
    );
    assert_eq!(l8.total_bytes(), 33 * 33);
    // DXT1 at 8x12: two blocks of eight bytes a row, three block rows.
    let dxt1 = PackedRows::of_level(8, 12, 0, (4, 4, 8));
    assert_eq!(
        dxt1,
        PackedRows {
            row_bytes: 16,
            rows: 3
        }
    );
}

#[test]
fn packed_rows_land_at_the_destination_pitch() {
    let rows = PackedRows {
        row_bytes: 3,
        rows: 2,
    };
    let src = [1u8, 2, 3, 4, 5, 6];
    let mut dst = [0u8; 8];
    assert!(copy_packed_rows(&src, &rows, &mut dst, 4));
    assert_eq!(dst, [1, 2, 3, 0, 4, 5, 6, 0]);
}

#[test]
fn the_padding_past_each_packed_row_reads_zero() {
    let rows = PackedRows {
        row_bytes: 3,
        rows: 2,
    };
    let src = [1u8, 2, 3, 4, 5, 6];
    // The level's bytes before the copy: another resource's, never zero.
    let mut dst = [0xEEu8; 8];
    assert!(copy_packed_rows(&src, &rows, &mut dst, 4));
    assert_eq!(dst, [1, 2, 3, 0, 4, 5, 6, 0]);
}

#[test]
fn a_short_side_copies_nothing() {
    let rows = PackedRows {
        row_bytes: 3,
        rows: 2,
    };
    let mut dst = [0u8; 8];
    assert!(!copy_packed_rows(&[1, 2, 3], &rows, &mut dst, 4));
    assert!(!copy_packed_rows(&[0; 6], &rows, &mut dst[..6], 4));
    assert!(!copy_packed_rows(&[0; 6], &rows, &mut dst, 2));
    assert_eq!(dst, [0; 8]);
    // The last row needs only its own bytes, not a whole pitch.
    assert!(copy_packed_rows(&[9; 6], &rows, &mut dst[..7], 4));
}

#[test]
fn an_extended_device_reports_the_whole_texture_budget() {
    assert_eq!(available_texture_mem(1 << 30, 1 << 20, true), 1 << 30);
    assert_eq!(
        available_texture_mem(1 << 30, 1 << 20, false),
        (1 << 30) - (1 << 20)
    );
    assert_eq!(available_texture_mem(1 << 34, 0, true), u32::MAX);
    assert_eq!(available_texture_mem(1 << 20, 1 << 30, false), 0);
}

#[test]
fn an_extended_state_reports_out_of_memory_as_out_of_video_memory() {
    assert_eq!(
        state_code(E_OUTOFMEMORY, true),
        D3DERR_OUTOFVIDEOMEMORY,
        "the code PresentEx and CheckDeviceState document"
    );
    assert_eq!(state_code(D3DERR_DEVICELOST, true), D3DERR_DEVICELOST);
    assert_eq!(state_code(D3D_OK, true), D3D_OK);
}

#[test]
fn a_plain_state_reports_every_code_as_it_is() {
    assert_eq!(
        state_code(E_OUTOFMEMORY, false),
        E_OUTOFMEMORY,
        "a plain device keeps the code it latched"
    );
    assert_eq!(state_code(D3DERR_DEVICELOST, false), D3DERR_DEVICELOST);
    assert_eq!(state_code(D3D_OK, false), D3D_OK);
}
