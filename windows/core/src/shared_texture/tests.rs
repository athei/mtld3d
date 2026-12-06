use mtld3d_types::{
    D3DFMT_A8R8G8B8, D3DFMT_A16B16G16R16F, D3DFMT_D24S8, D3DFMT_DXT1, D3DFMT_R5G6B5,
    D3DFMT_X8R8G8B8, D3DUSAGE_AUTOGENMIPMAP, D3DUSAGE_DEPTHSTENCIL, D3DUSAGE_DYNAMIC,
    D3DUSAGE_RENDERTARGET,
};

use super::*;

/// The bytes of a record as the other runtime writes them for a 2D texture.
///
/// A `port` service name, one level, one slice, one sample, a sampled render
/// target shared through a legacy handle, no keyed mutex.
fn record_bytes(width: u32, height: u32, format: u32) -> [u8; RECORD_LEN] {
    let mut bytes = [0; RECORD_LEN];
    bytes[..4].copy_from_slice(b"port");
    for (offset, value) in [
        (56, D3D11_RESOURCE_DIMENSION_TEXTURE2D),
        (60, width),
        (64, height),
        (68, 1),
        (72, 1),
        (76, format),
        (80, 1),
        (92, 0x28),
        (100, 0x2),
    ] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

#[test]
fn only_the_two_bgra_formats_share() {
    assert!(shares_format(D3DFMT_A8R8G8B8));
    assert!(shares_format(D3DFMT_X8R8G8B8));
    for format in [
        D3DFMT_R5G6B5,
        D3DFMT_A16B16G16R16F,
        D3DFMT_DXT1,
        D3DFMT_D24S8,
    ] {
        assert!(!shares_format(format), "format {format}");
    }
}

#[test]
fn a_single_level_plain_or_render_target_texture_shares() {
    for usage in [0, D3DUSAGE_RENDERTARGET] {
        for format in [D3DFMT_A8R8G8B8, D3DFMT_X8R8G8B8] {
            assert_eq!(shape_refusal(1, usage, format), None);
        }
    }
}

#[test]
fn a_mip_chain_is_refused_before_usage_and_format() {
    for levels in [0, 2, 12] {
        assert_eq!(
            shape_refusal(levels, D3DUSAGE_DYNAMIC, D3DFMT_DXT1),
            Some(ShapeRefusal::Levels)
        );
    }
}

#[test]
fn every_usage_but_render_target_is_refused() {
    for usage in [
        D3DUSAGE_DYNAMIC,
        D3DUSAGE_DEPTHSTENCIL,
        D3DUSAGE_AUTOGENMIPMAP,
        D3DUSAGE_RENDERTARGET | D3DUSAGE_DYNAMIC,
    ] {
        assert_eq!(
            shape_refusal(1, usage, D3DFMT_A8R8G8B8),
            Some(ShapeRefusal::Usage),
            "usage {usage:#x}"
        );
    }
}

#[test]
fn an_unshared_format_is_refused() {
    assert_eq!(
        shape_refusal(1, D3DUSAGE_RENDERTARGET, D3DFMT_A16B16G16R16F),
        Some(ShapeRefusal::Format)
    );
}

#[test]
fn every_refusal_has_its_own_reason() {
    let reasons = [
        ShapeRefusal::Levels.reason(),
        ShapeRefusal::Usage.reason(),
        ShapeRefusal::Format.reason(),
    ];
    assert!(reasons.iter().all(|reason| !reason.is_empty()));
    for (index, reason) in reasons.iter().enumerate() {
        assert!(
            !reasons[..index].contains(reason),
            "reason {index} repeats an earlier one"
        );
    }
}

#[test]
fn every_refusal_has_its_own_key() {
    let keys = [
        ShapeRefusal::Levels.key(),
        ShapeRefusal::Usage.key(),
        ShapeRefusal::Format.key(),
    ];
    for (index, key) in keys.iter().enumerate() {
        assert!(
            !keys[..index].contains(key),
            "key {index} repeats an earlier one"
        );
    }
}

#[test]
fn record_read_errors_map_to_their_hresults() {
    let cases = [
        (
            RecordReadError::NoDevice { status: -1 },
            D3DERR_NOTAVAILABLE,
        ),
        (
            RecordReadError::NoResource { status: -2 },
            D3DERR_INVALIDCALL,
        ),
        (
            RecordReadError::ForeignRecord { len: 64 },
            D3DERR_NOTAVAILABLE,
        ),
        (
            RecordReadError::OpenFailed { status: -3 },
            D3DERR_INVALIDCALL,
        ),
    ];
    for (index, (error, hresult)) in cases.iter().enumerate() {
        assert_eq!(error.hresult(), *hresult, "{error:?}");
        assert!(!error.reason().is_empty(), "{error:?}");
        assert!(
            cases[..index]
                .iter()
                .all(|(earlier, _)| earlier.reason() != error.reason()),
            "{error:?} repeats an earlier reason"
        );
    }
}

#[test]
fn every_record_read_error_has_its_own_key() {
    let keys = [
        RecordReadError::NoDevice { status: -1 }.key(),
        RecordReadError::NoResource { status: -1 }.key(),
        RecordReadError::ForeignRecord { len: 0 }.key(),
        RecordReadError::OpenFailed { status: -1 }.key(),
    ];
    for (index, key) in keys.iter().enumerate() {
        assert!(
            !keys[..index].contains(key),
            "key {index} repeats an earlier one"
        );
    }
}

#[test]
fn a_record_read_error_reads_as_its_reason_and_what_the_call_reported() {
    let status = 0xc000_000d_u32.cast_signed();
    assert_eq!(
        RecordReadError::NoResource { status }.to_string(),
        "the handle names no shared resource (status 0xc000000d)"
    );
    assert_eq!(
        RecordReadError::ForeignRecord { len: 64 }.to_string(),
        "the shared resource carries no texture record of the Direct3D 11 runtime (64 bytes of \
         runtime data)"
    );
}

#[test]
fn a_share_create_error_names_its_step_and_status() {
    let status = 0xc000_000d_u32.cast_signed();
    assert_eq!(
        ShareCreateError::NoDevice { status }.to_string(),
        "no D3DKMT device to create the shared resource on (status 0xc000000d)"
    );
    assert_eq!(
        ShareCreateError::CreateFailed { status }.to_string(),
        "D3DKMTCreateAllocation2 created no shared resource (status 0xc000000d)"
    );
}

#[test]
fn a_global_handle_has_one_of_its_two_top_bits() {
    assert_eq!(global_handle(0x4000_0042), Some(0x4000_0042));
    assert_eq!(global_handle(0x8000_0001), Some(0x8000_0001));
    assert_eq!(global_handle(0xc000_0abc), Some(0xc000_0abc));
}

#[test]
fn an_nt_handle_or_a_pointer_is_no_global_handle() {
    assert_eq!(global_handle(0), None);
    assert_eq!(global_handle(0x1f4), None);
    assert_eq!(global_handle(0x3fff_ffff), None);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(global_handle(0x1_4000_0042), None);
}

/// Each word of the record holds its own value, so a field read from another's offset fails.
///
/// The words the record does not expose (sample quality, usage, CPU access
/// and texture layout) hold values of their own too.
#[test]
fn each_record_field_is_read_from_its_own_offset() {
    let mut bytes = [0; RECORD_LEN];
    bytes[..4].copy_from_slice(b"peer");
    bytes[SHARED_TEXTURE_NAME_LEN - 1] = b'z';
    for (offset, value) in [
        (56, D3D11_RESOURCE_DIMENSION_TEXTURE2D),
        (60, 2048),
        (64, 1024),
        (68, 5),
        (72, 6),
        (76, 87),
        (80, 7),
        (84, 0x0b),
        (88, 0x0c),
        (92, 0x28),
        (96, 0x0d),
        (100, 0x802),
        (104, 0x0e),
        (108, 0x1234),
    ] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    let record = SharedTextureRecord::from_bytes(&bytes);
    assert_eq!(&record.service_name()[..5], b"peer\0");
    assert_eq!(record.service_name()[SHARED_TEXTURE_NAME_LEN - 1], b'z');
    assert_eq!(record.dimension(), D3D11_RESOURCE_DIMENSION_TEXTURE2D);
    assert_eq!(record.extent(), (2048, 1024));
    assert_eq!(record.mip_levels(), 5);
    assert_eq!(record.array_size(), 6);
    assert_eq!(record.format(), 87);
    assert_eq!(record.sample_count(), 7);
    assert_eq!(record.bind_flags(), 0x28);
    assert_eq!(record.misc_flags(), 0x802);
    assert_eq!(record.keyed_mutex(), 0x1234);
}

#[test]
fn a_record_of_another_shape_does_not_describe_the_texture() {
    let texture = || record_bytes(640, 480, 87);
    assert!(SharedTextureRecord::from_bytes(&texture()).describes_texture(640, 480));
    assert!(!SharedTextureRecord::from_bytes(&texture()).describes_texture(640, 481));
    assert!(!SharedTextureRecord::from_bytes(&texture()).describes_texture(641, 480));
    // A 3D texture, a two-slice array and a four-sample texture of the extent.
    for (offset, value) in [(56, 4_u32), (72, 2), (80, 4)] {
        let mut bytes = texture();
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        assert!(
            !SharedTextureRecord::from_bytes(&bytes).describes_texture(640, 480),
            "word at {offset} = {value}"
        );
    }
    // A sample count of zero is what a description leaves when it never set one.
    let mut bytes = texture();
    bytes[80..84].copy_from_slice(&0_u32.to_le_bytes());
    assert!(SharedTextureRecord::from_bytes(&bytes).describes_texture(640, 480));
}

/// A name filling every byte but the terminator, so a short copy shows.
fn full_name() -> [u8; SHARED_TEXTURE_NAME_LEN] {
    let mut name = [b'n'; SHARED_TEXTURE_NAME_LEN];
    name[SHARED_TEXTURE_NAME_LEN - 1] = 0;
    name
}

/// The record of an exported texture reads back as the texture it was built for.
#[test]
fn an_exported_record_reads_back_as_its_texture() {
    for (d3d_format, dxgi_format) in [(D3DFMT_A8R8G8B8, 87), (D3DFMT_X8R8G8B8, 88)] {
        let bytes = export_record(&full_name(), 128, 64, d3d_format).expect("a shared format");
        let record = SharedTextureRecord::from_bytes(&bytes);
        assert_eq!(record.service_name(), &full_name());
        assert!(record.describes_texture(128, 64));
        assert_eq!(record.dimension(), D3D11_RESOURCE_DIMENSION_TEXTURE2D);
        assert_eq!(record.extent(), (128, 64));
        assert_eq!(record.mip_levels(), 1);
        assert_eq!(record.array_size(), 1);
        assert_eq!(record.format(), dxgi_format);
        assert_eq!(record.sample_count(), 1);
        assert_eq!(record.bind_flags(), 0x28);
        assert_eq!(record.misc_flags(), 0x2);
        assert_eq!(record.keyed_mutex(), 0);
    }
}

/// The padding and the words the record does not expose are zero.
///
/// Zero sample quality, `D3D11_USAGE_DEFAULT`, no CPU access and the
/// undefined texture layout.
#[test]
fn an_exported_record_leaves_padding_quality_usage_cpu_access_and_layout_zero() {
    let bytes = export_record(&full_name(), 16, 16, D3DFMT_A8R8G8B8).expect("a shared format");
    assert_eq!(&bytes[54..56], &[0, 0]);
    for offset in [84, 88, 96, 104] {
        assert_eq!(word(&bytes, offset), 0, "word at {offset}");
    }
}

#[test]
fn no_record_is_built_for_an_unshared_format() {
    for format in [
        D3DFMT_R5G6B5,
        D3DFMT_A16B16G16R16F,
        D3DFMT_DXT1,
        D3DFMT_D24S8,
    ] {
        assert_eq!(
            export_record(&full_name(), 16, 16, format),
            None,
            "{format}"
        );
    }
}
