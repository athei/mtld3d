//! Device + factory lifecycle.
//!
//! `IDirect3D9` queries, caps, `TestCooperativeLevel`, and `Reset`
//! (state-default restore, resize, malformed input).

use std::{
    sync::{Mutex, MutexGuard, PoisonError},
    time::Duration,
};

use mtld3d_core::display_mode::{served_modes, served_sizes};
use mtld3d_tests::{
    CHILD_BOUND, ChildEnd, Harness, PosVertex, StateBlock, Texture, TexturedVertex,
    assert_child_passed_one_test, assert_child_started_one_test, assert_pixel_eq, config_var,
    copy_test_executable, current_test_path, display_mode_holder, run_child, spawn_scoped,
};
use mtld3d_types::{
    Caps2, D3D_OK, D3DDISPLAYMODE, D3DERR_DEVICENOTRESET, D3DERR_INVALIDCALL, D3DERR_NOTAVAILABLE,
    D3DERR_NOTFOUND, D3DFILL_SOLID, D3DFMT_A1R5G5B5, D3DFMT_A2R10G10B10, D3DFMT_A8B8G8R8,
    D3DFMT_A8R8G8B8, D3DFMT_A16B16G16R16, D3DFMT_A16B16G16R16F, D3DFMT_A32B32G32R32F, D3DFMT_ATI1,
    D3DFMT_D24S8, D3DFMT_DF16, D3DFMT_DF24, D3DFMT_DXT1, D3DFMT_G16R16, D3DFMT_G16R16F,
    D3DFMT_G32R32F, D3DFMT_INDEX16, D3DFMT_L8, D3DFMT_NV12, D3DFMT_R5G6B5, D3DFMT_R8G8B8,
    D3DFMT_R16F, D3DFMT_R32F, D3DFMT_UYVY, D3DFMT_X1R5G5B5, D3DFMT_X8B8G8R8, D3DFMT_X8R8G8B8,
    D3DFMT_YUY2, D3DFMT_YV12, D3DFVF_DIFFUSE, D3DFVF_TEX1, D3DFVF_XYZ, D3DLOCK_READONLY,
    D3DMULTISAMPLE_2_SAMPLES, D3DMULTISAMPLE_4_SAMPLES, D3DMULTISAMPLE_8_SAMPLES, D3DOK_NOAUTOGEN,
    D3DPOOL_DEFAULT, D3DPOOL_MANAGED, D3DPOOL_SCRATCH, D3DPOOL_SYSTEMMEM, D3DPRESENT_INTERVAL_FOUR,
    D3DPRESENT_INTERVAL_IMMEDIATE, D3DPRESENT_INTERVAL_ONE, D3DPRESENT_INTERVAL_THREE,
    D3DPRESENT_INTERVAL_TWO, D3DPRESENT_PARAMETERS, D3DPT_TRIANGLELIST, D3DRS_COLORWRITEENABLE,
    D3DRS_FILLMODE, D3DRS_LIGHTING, D3DRTYPE_CUBETEXTURE, D3DRTYPE_SURFACE, D3DRTYPE_TEXTURE,
    D3DRTYPE_VOLUME, D3DRTYPE_VOLUMETEXTURE, D3DSAMP_ADDRESSU, D3DSBT_ALL, D3DSWAPEFFECT_DISCARD,
    D3DTADDRESS_CLAMP, D3DTADDRESS_WRAP, D3DTOP_MODULATE, D3DTOP_SELECTARG1, D3DTS_WORLD,
    D3DTSS_COLOROP, D3DUSAGE_AUTOGENMIPMAP, D3DUSAGE_DEPTHSTENCIL, D3DUSAGE_DYNAMIC,
    D3DUSAGE_QUERY_FILTER, D3DUSAGE_QUERY_POSTPIXELSHADER_BLENDING, D3DUSAGE_QUERY_SRGBREAD,
    D3DUSAGE_QUERY_SRGBWRITE, D3DUSAGE_QUERY_VERTEXTEXTURE, D3DUSAGE_QUERY_WRAPANDMIP,
    D3DUSAGE_RENDERTARGET, D3DVIEWPORT9, DevCaps, TextureCaps,
};

#[test]
fn adapter_basics() {
    let h = Harness::factory_only();
    assert_eq!(h.adapter_count(), 1, "single adapter expected");

    let id = h.adapter_identifier();
    assert_ne!(id.driver[0], 0, "driver string should be populated");
    assert_ne!(
        id.description[0], 0,
        "description string should be populated"
    );

    let mut mode = D3DDISPLAYMODE {
        width: 0,
        height: 0,
        refresh_rate: 0,
        format: 0,
    };
    assert_eq!(
        h.adapter_display_mode(&mut mode),
        0,
        "GetAdapterDisplayMode"
    );
    assert!(mode.width > 0 && mode.height > 0, "display mode is empty");
    assert_eq!(mode.format, D3DFMT_X8R8G8B8, "display mode format");
}

/// Oblivion compares the head of `Driver` case-insensitively.
///
/// It takes its shader level from that prefix, so each spoofed string has to
/// keep starting with `nv` or `ati`.
#[test]
fn a_spoofed_adapter_reports_its_vendors_driver_prefix() {
    let spoofs: [(&str, &[u8]); 2] = [
        ("adapter.spoof=nvidia", b"nv"),
        ("adapter.spoof=amd", b"ati"),
    ];
    for (entries, prefix) in spoofs {
        let id = Harness::factory_only_with_config(entries).adapter_identifier();
        assert!(
            id.driver[..prefix.len()].eq_ignore_ascii_case(prefix),
            "{entries}: driver string {:?}",
            &id.driver[..prefix.len()]
        );
    }
}

#[test]
fn adapter_mode_enumeration() {
    let h = Harness::factory_only();
    let n = h.adapter_mode_count(D3DFMT_X8R8G8B8);
    assert!(n > 0, "GetAdapterModeCount should be > 0");

    let mut mode = D3DDISPLAYMODE {
        width: 0,
        height: 0,
        refresh_rate: 0,
        format: 0,
    };
    assert_eq!(
        h.enum_adapter_modes(D3DFMT_X8R8G8B8, 0, &mut mode),
        0,
        "EnumAdapterModes(0)"
    );
    assert!(
        mode.width > 0 && mode.height > 0,
        "enumerated mode is empty"
    );

    assert_ne!(
        h.enum_adapter_modes(D3DFMT_X8R8G8B8, n + 10, &mut mode),
        0,
        "EnumAdapterModes out-of-range must reject",
    );
}

#[test]
fn a_display_max_resolutions_bound_serves_the_largest_sizes_at_every_rate() {
    // An interface whose configuration bounds the list to three sizes serves
    // the three largest of those an unbounded one serves, by pixel count,
    // the desktop among them, each at every rate the unbounded list carries.
    let unbounded = served_modes_of(&Harness::factory_only());
    let bounded = served_modes_of(&Harness::factory_only_with_config(
        "display.maxResolutions=3",
    ));
    let &(desktop, _) = unbounded
        .last()
        .expect("the unbounded list serves the desktop");
    // `served_sizes` takes the desktop as the first settable size.
    let sizes: Vec<(u32, u32)> = core::iter::once(desktop)
        .chain(unbounded.iter().map(|&(size, _)| size))
        .collect();
    let expected = served_modes(unbounded.iter().copied(), &served_sizes(&sizes, 3));
    assert_eq!(bounded, expected, "unbounded list {unbounded:?}");
    assert!(
        bounded.iter().any(|&(size, _)| size == desktop),
        "the bound leaves out the desktop {desktop:?}: {bounded:?}"
    );
}

#[test]
fn check_device_type_accept_and_reject() {
    let h = Harness::factory_only();
    assert_eq!(
        h.check_device_type(D3DFMT_X8R8G8B8, D3DFMT_X8R8G8B8, true),
        0,
        "X8R8G8B8 windowed device should be supported",
    );
    assert_eq!(
        h.check_device_type(D3DFMT_A2R10G10B10, D3DFMT_X8R8G8B8, true),
        D3DERR_NOTAVAILABLE,
        "A2R10G10B10 adapter format must be NOTAVAILABLE",
    );
}

#[test]
fn check_device_format_accept_and_reject() {
    let h = Harness::factory_only();
    assert_eq!(
        h.check_device_format(D3DFMT_X8R8G8B8, 0, D3DRTYPE_TEXTURE, D3DFMT_DXT1),
        0,
        "DXT1 texture should be supported",
    );
    assert_eq!(
        h.check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_DEPTHSTENCIL,
            D3DRTYPE_TEXTURE,
            D3DFMT_D24S8
        ),
        0,
        "D24S8 depth-stencil should be supported",
    );
    assert_eq!(
        h.check_device_format(D3DFMT_X8R8G8B8, 0, D3DRTYPE_TEXTURE, D3DFMT_A2R10G10B10),
        0,
        "A2R10G10B10 texture should be supported",
    );
    // D3DUSAGE_AUTOGENMIPMAP needs render-target capability. A renderable
    // format succeeds; a supported-but-non-renderable format (DXT1) returns the
    // success code D3DOK_NOAUTOGEN, not D3D_OK.
    assert_eq!(
        h.check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_AUTOGENMIPMAP,
            D3DRTYPE_TEXTURE,
            D3DFMT_X8R8G8B8
        ),
        0,
        "AUTOGENMIPMAP on a renderable format is D3D_OK",
    );
    assert_eq!(
        h.check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_AUTOGENMIPMAP,
            D3DRTYPE_TEXTURE,
            D3DFMT_DXT1
        ),
        D3DOK_NOAUTOGEN,
        "AUTOGENMIPMAP on a non-renderable format is D3DOK_NOAUTOGEN",
    );
    assert_eq!(
        h.check_device_format(D3DFMT_X8R8G8B8, 0, D3DRTYPE_CUBETEXTURE, D3DFMT_DXT1),
        D3D_OK,
        "DXT1 cube sampling must agree with CreateCubeTexture",
    );
    assert_eq!(
        h.check_device_format(D3DFMT_X8R8G8B8, 0, D3DRTYPE_CUBETEXTURE, D3DFMT_ATI1),
        D3DERR_NOTAVAILABLE,
        "ATI1 cube sampling remains unavailable",
    );
    assert_eq!(
        h.check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_AUTOGENMIPMAP,
            D3DRTYPE_CUBETEXTURE,
            D3DFMT_A8R8G8B8,
        ),
        D3D_OK,
        "cube autogen is advertised for renderable color formats",
    );
    assert_eq!(
        h.check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_RENDERTARGET | D3DUSAGE_AUTOGENMIPMAP,
            D3DRTYPE_CUBETEXTURE,
            D3DFMT_A8R8G8B8,
        ),
        D3D_OK,
        "cube render-target autogen query agrees with creation",
    );
}

#[test]
fn volume_format_queries_match_gpu_creation() {
    let h = Harness::new();
    for resource_type in [D3DRTYPE_VOLUMETEXTURE, D3DRTYPE_VOLUME] {
        assert_eq!(
            h.check_device_format(D3DFMT_X8R8G8B8, 0, resource_type, D3DFMT_A8R8G8B8),
            D3D_OK,
            "an A8R8G8B8 volume is advertised for resource type {resource_type}",
        );
    }
    assert_eq!(
        h.create_volume_texture([4, 4, 4], 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED),
        D3D_OK,
        "the advertised managed volume creates",
    );

    assert_eq!(
        h.check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_DYNAMIC,
            D3DRTYPE_VOLUMETEXTURE,
            D3DFMT_A8R8G8B8,
        ),
        D3D_OK,
        "a dynamic A8R8G8B8 volume is advertised",
    );
    assert_eq!(
        h.create_volume_texture(
            [4, 4, 4],
            1,
            D3DUSAGE_DYNAMIC,
            D3DFMT_A8R8G8B8,
            D3DPOOL_DEFAULT,
        ),
        D3D_OK,
        "the advertised dynamic volume creates",
    );

    for (usage, name) in [
        (D3DUSAGE_RENDERTARGET, "RENDERTARGET"),
        (D3DUSAGE_DEPTHSTENCIL, "DEPTHSTENCIL"),
        (D3DUSAGE_AUTOGENMIPMAP, "AUTOGENMIPMAP"),
    ] {
        assert_eq!(
            h.check_device_format(
                D3DFMT_X8R8G8B8,
                usage,
                D3DRTYPE_VOLUMETEXTURE,
                D3DFMT_A8R8G8B8,
            ),
            D3DERR_NOTAVAILABLE,
            "{name} is not available on a volume texture",
        );
        assert_eq!(
            h.create_volume_texture([4, 4, 4], 1, usage, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT,),
            D3DERR_INVALIDCALL,
            "CreateVolumeTexture rejects {name}",
        );
    }

    assert_eq!(
        h.check_device_format(D3DFMT_X8R8G8B8, 0, D3DRTYPE_VOLUMETEXTURE, D3DFMT_DXT1),
        D3D_OK,
        "native DXT1 volume sampling is available",
    );
    assert_eq!(
        h.create_volume_texture([4, 4, 4], 1, 0, D3DFMT_DXT1, D3DPOOL_DEFAULT),
        D3D_OK,
        "a GPU-backed DXT1 volume creates",
    );
    assert_eq!(
        h.create_volume_texture([4, 4, 4], 1, 0, D3DFMT_DXT1, D3DPOOL_SCRATCH),
        D3D_OK,
        "the CPU-only scratch exception remains creatable",
    );
}

#[test]
fn surface_queries_reject_the_sampling_only_usage_bits() {
    // A query may only carry the usage its resource type expresses. A plain
    // D3DRTYPE_SURFACE is never bound as a shader resource, so every
    // sampling-only bit answers NOTAVAILABLE on one whatever the format,
    // while the same probe on a D3DRTYPE_TEXTURE answers on the format.
    let h = Harness::factory_only();
    for (usage, name) in [
        (D3DUSAGE_QUERY_FILTER, "QUERY_FILTER"),
        (D3DUSAGE_QUERY_SRGBREAD, "QUERY_SRGBREAD"),
        (D3DUSAGE_QUERY_VERTEXTEXTURE, "QUERY_VERTEXTEXTURE"),
        (D3DUSAGE_QUERY_WRAPANDMIP, "QUERY_WRAPANDMIP"),
        (D3DUSAGE_DYNAMIC, "DYNAMIC"),
    ] {
        assert_eq!(
            h.check_device_format(D3DFMT_X8R8G8B8, usage, D3DRTYPE_SURFACE, D3DFMT_A8R8G8B8),
            D3DERR_NOTAVAILABLE,
            "{name} is not a question a plain surface can answer",
        );
        assert_eq!(
            h.check_device_format(D3DFMT_X8R8G8B8, usage, D3DRTYPE_TEXTURE, D3DFMT_A8R8G8B8),
            D3D_OK,
            "{name} on a sampled texture answers on the format",
        );
    }
    // The bits a surface does express keep their answers: the two bindings,
    // the blend question, and the sRGB encode beside a render target.
    for (usage, name) in [
        (D3DUSAGE_RENDERTARGET, "RENDERTARGET"),
        (
            D3DUSAGE_QUERY_POSTPIXELSHADER_BLENDING,
            "QUERY_POSTPIXELSHADER_BLENDING",
        ),
        (
            D3DUSAGE_RENDERTARGET | D3DUSAGE_QUERY_SRGBWRITE,
            "RENDERTARGET | QUERY_SRGBWRITE",
        ),
    ] {
        assert_eq!(
            h.check_device_format(D3DFMT_X8R8G8B8, usage, D3DRTYPE_SURFACE, D3DFMT_A8R8G8B8),
            D3D_OK,
            "{name} stays advertised for a surface",
        );
    }
    // SRGBWRITE describes the render pass, so on its own it is not a
    // surface question.
    assert_eq!(
        h.check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_QUERY_SRGBWRITE,
            D3DRTYPE_SURFACE,
            D3DFMT_A8R8G8B8
        ),
        D3DERR_NOTAVAILABLE,
        "SRGBWRITE without RENDERTARGET is not a surface question",
    );
}

/// The D3D9 wide-channel texture formats.
///
/// 16-bit unorm plus the half- and single-precision floats.
/// Engines that render HDR internally pick a scene target from this set after
/// probing `CheckDeviceFormat`, so the probe and the create path have to give
/// the same answer for every member.
const WIDE_FORMATS: [(u32, &str); 8] = [
    (D3DFMT_G16R16, "G16R16"),
    (D3DFMT_A16B16G16R16, "A16B16G16R16"),
    (D3DFMT_R16F, "R16F"),
    (D3DFMT_G16R16F, "G16R16F"),
    (D3DFMT_A16B16G16R16F, "A16B16G16R16F"),
    (D3DFMT_R32F, "R32F"),
    (D3DFMT_G32R32F, "G32R32F"),
    (D3DFMT_A32B32G32R32F, "A32B32G32R32F"),
];

#[test]
fn check_device_format_advertises_the_wide_channel_family() {
    let h = Harness::factory_only();
    for (fmt, name) in WIDE_FORMATS {
        assert_eq!(
            h.check_device_format(D3DFMT_X8R8G8B8, 0, D3DRTYPE_TEXTURE, fmt),
            D3D_OK,
            "{name} texture must be advertised",
        );
        assert_eq!(
            h.check_device_format(
                D3DFMT_X8R8G8B8,
                D3DUSAGE_RENDERTARGET,
                D3DRTYPE_SURFACE,
                fmt
            ),
            D3D_OK,
            "{name} render target must be advertised",
        );
        assert_eq!(
            h.check_device_format(
                D3DFMT_X8R8G8B8,
                D3DUSAGE_QUERY_POSTPIXELSHADER_BLENDING,
                D3DRTYPE_TEXTURE,
                fmt
            ),
            D3D_OK,
            "{name} blends as a render target",
        );
        // No float format has an sRGB twin, so the sRGB queries stay negative.
        assert_eq!(
            h.check_device_format(
                D3DFMT_X8R8G8B8,
                D3DUSAGE_QUERY_SRGBREAD,
                D3DRTYPE_TEXTURE,
                fmt
            ),
            D3DERR_NOTAVAILABLE,
            "{name} has no sRGB decode",
        );
    }
}

#[test]
fn wide_channel_family_creates_what_check_device_format_advertises() {
    // The bug this pins: the probe answered NOTAVAILABLE for formats the
    // create paths accepted, so an engine that asks first concluded the whole
    // family was missing and shut down instead of falling back.
    let h = Harness::new();
    for (fmt, name) in WIDE_FORMATS {
        let advertised = h.check_device_format(D3DFMT_X8R8G8B8, 0, D3DRTYPE_TEXTURE, fmt);
        assert_eq!(advertised, D3D_OK, "{name} texture probe");
        // Panics with the HRESULT if the create disagrees with the probe.
        drop(h.create_texture(32, 32, 1, 0, fmt, D3DPOOL_MANAGED));

        // Cube maps too: an environment-map lookup table in G16R16 is the
        // second thing an HDR engine creates after its scene target.
        let advertised = h.check_device_format(D3DFMT_X8R8G8B8, 0, D3DRTYPE_CUBETEXTURE, fmt);
        assert_eq!(advertised, D3D_OK, "{name} cube probe");
        assert_eq!(
            h.create_cube_texture(16, 1, 0, fmt, D3DPOOL_MANAGED),
            D3D_OK,
            "{name} CreateCubeTexture",
        );

        let advertised = h.check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_RENDERTARGET,
            D3DRTYPE_SURFACE,
            fmt,
        );
        assert_eq!(advertised, D3D_OK, "{name} render-target probe");
        assert_eq!(
            h.create_render_target_hr(32, 32, fmt),
            D3D_OK,
            "{name} CreateRenderTarget",
        );
    }
}

/// The three colour formats a Source-engine title probes for its image cache.
///
/// `A8B8G8R8` / `X8B8G8R8` back Metal's native `RGBA8Unorm`, so they answer
/// yes to everything the 32-bit family does, sRGB decode included. `R8G8B8`
/// has no Metal counterpart and is widened into a BGRA8 backing by the upload
/// pass, which serves sampling but not rendering, so the render-target answers
/// stay negative and `CreateRenderTarget` is rejected to match.
#[test]
fn check_device_format_answers_for_the_reversed_channel_and_24_bit_formats() {
    let h = Harness::new();
    for (fmt, name) in [
        (D3DFMT_A8B8G8R8, "A8B8G8R8"),
        (D3DFMT_X8B8G8R8, "X8B8G8R8"),
        (D3DFMT_R8G8B8, "R8G8B8"),
    ] {
        assert_eq!(
            h.check_device_format(D3DFMT_X8R8G8B8, 0, D3DRTYPE_TEXTURE, fmt),
            D3D_OK,
            "{name} texture must be advertised",
        );
        assert_eq!(
            h.check_device_format(D3DFMT_X8R8G8B8, 0, D3DRTYPE_CUBETEXTURE, fmt),
            D3D_OK,
            "{name} cube texture must be advertised",
        );
        assert_eq!(
            h.check_device_format(
                D3DFMT_X8R8G8B8,
                D3DUSAGE_QUERY_FILTER,
                D3DRTYPE_TEXTURE,
                fmt
            ),
            D3D_OK,
            "{name} filters",
        );
        // Every one of the three is backed by an sRGB-twinned Metal format,
        // so `D3DSAMP_SRGBTEXTURE` is a real hardware decode on all of them.
        assert_eq!(
            h.check_device_format(
                D3DFMT_X8R8G8B8,
                D3DUSAGE_QUERY_SRGBREAD,
                D3DRTYPE_TEXTURE,
                fmt
            ),
            D3D_OK,
            "{name} has an sRGB decode",
        );
        // The probe and the create agree, which is the whole point of the
        // advertisement: an engine that asks first must not be told no.
        drop(h.create_texture(32, 32, 1, 0, fmt, D3DPOOL_MANAGED));
    }

    for (fmt, name) in [(D3DFMT_A8B8G8R8, "A8B8G8R8"), (D3DFMT_X8B8G8R8, "X8B8G8R8")] {
        assert_eq!(
            h.check_device_format(
                D3DFMT_X8R8G8B8,
                D3DUSAGE_RENDERTARGET,
                D3DRTYPE_SURFACE,
                fmt
            ),
            D3D_OK,
            "{name} renders",
        );
        assert_eq!(
            h.check_device_format(
                D3DFMT_X8R8G8B8,
                D3DUSAGE_RENDERTARGET | D3DUSAGE_QUERY_SRGBWRITE,
                D3DRTYPE_SURFACE,
                fmt
            ),
            D3D_OK,
            "{name} encodes sRGB on write",
        );
        assert_eq!(
            h.create_render_target_hr(32, 32, fmt),
            D3D_OK,
            "{name} CreateRenderTarget",
        );
    }

    assert_eq!(
        h.check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_RENDERTARGET,
            D3DRTYPE_SURFACE,
            D3DFMT_R8G8B8
        ),
        D3DERR_NOTAVAILABLE,
        "a format widened on upload is not a render target",
    );
    assert_ne!(
        h.create_render_target_hr(32, 32, D3DFMT_R8G8B8),
        D3D_OK,
        "CreateRenderTarget(R8G8B8) rejected to match the probe",
    );
    // A 24-bit system-memory surface is what a title locks to feed its
    // texture cache, and it is the store `GetDC` wraps a 24-bit DIB around.
    drop(h.create_offscreen_plain_surface(32, 32, D3DFMT_R8G8B8, D3DPOOL_SYSTEMMEM));
}

#[test]
fn check_format_conversion() {
    let h = Harness::factory_only();
    assert_eq!(
        h.check_device_format_conversion(D3DFMT_A8R8G8B8, D3DFMT_A8R8G8B8),
        0,
        "identity conversion should succeed",
    );
    // X8R8G8B8 and A8R8G8B8 are the same 32-bit RGB family, so this is a
    // present-compatible conversion that must succeed — consistent with the
    // CheckDeviceType format matrix that treats the X8/A8 pair as equivalent.
    assert_eq!(
        h.check_device_format_conversion(D3DFMT_A8R8G8B8, D3DFMT_X8R8G8B8),
        0,
        "X8R8G8B8 <-> A8R8G8B8 is a valid 32-bit-family conversion",
    );
    // A cross-family target (compressed DXT1) is not present-compatible.
    assert_eq!(
        h.check_device_format_conversion(D3DFMT_A8R8G8B8, D3DFMT_DXT1),
        D3DERR_NOTAVAILABLE,
        "mismatched conversion must reject",
    );
    // StretchRect converts the renderable colour formats and the packed YUV
    // formats into a renderable colour format (render-quad sample/decode), and
    // the query answers yes for these rows, as every desktop driver does. For L8
    // the query answers identity only, as source and as destination, although
    // StretchRect converts it.
    assert_eq!(
        h.check_device_format_conversion(D3DFMT_R5G6B5, D3DFMT_X8R8G8B8),
        D3D_OK,
        "R5G6B5 -> X8R8G8B8 is a supported StretchRect conversion",
    );
    assert_eq!(
        h.check_device_format_conversion(D3DFMT_YUY2, D3DFMT_X8R8G8B8),
        D3D_OK,
        "YUY2 -> X8R8G8B8 is decoded by the StretchRect render quad",
    );
    // A conversion destination has to be renderable, since the quad draws into
    // it, so the conversion answer follows the device's render-target answer.
    let r5g6b5_renders = h.check_device_format(
        D3DFMT_X8R8G8B8,
        D3DUSAGE_RENDERTARGET,
        D3DRTYPE_SURFACE,
        D3DFMT_R5G6B5,
    ) == D3D_OK;
    assert_eq!(
        h.check_device_format_conversion(D3DFMT_UYVY, D3DFMT_R5G6B5),
        if r5g6b5_renders {
            D3D_OK
        } else {
            D3DERR_NOTAVAILABLE
        },
        "UYVY -> R5G6B5 is decoded by the StretchRect render quad where R5G6B5 renders",
    );
    // YUV destinations reject because they do not render; L8 renders but
    // answers identity only.
    assert_eq!(
        h.check_device_format_conversion(D3DFMT_X8R8G8B8, D3DFMT_YUY2),
        D3DERR_NOTAVAILABLE,
        "RGB -> YUY2 is not a conversion target",
    );
    assert_eq!(
        h.check_device_format_conversion(D3DFMT_X8R8G8B8, D3DFMT_L8),
        D3DERR_NOTAVAILABLE,
        "RGB -> L8 is not a conversion target",
    );
    assert_eq!(
        h.check_device_format_conversion(D3DFMT_L8, D3DFMT_X8R8G8B8),
        D3DERR_NOTAVAILABLE,
        "L8 -> RGB is not advertised as a conversion",
    );
    // A format converts to itself, L8 included.
    assert_eq!(
        h.check_device_format_conversion(D3DFMT_L8, D3DFMT_L8),
        D3D_OK,
        "identity conversion holds for non-RGB formats too",
    );
}

#[test]
fn windowed_device_type_follows_format_conversion() {
    // The runtime requires windowed CheckDeviceType to equal
    // CheckDeviceFormat(RT, bb) && CheckDeviceFormatConversion(bb, display),
    // so the answer for a 16-bit backbuffer on a 32-bit display is whatever
    // this device says about rendering into R5G6B5. Deriving it here rather
    // than pinning the answer keeps the identity the assertion, which is the
    // contract.
    // Fullscreen has no present conversion and rejects the pair either way.
    let h = Harness::factory_only();
    assert_eq!(
        h.check_device_format_conversion(D3DFMT_R5G6B5, D3DFMT_X8R8G8B8),
        D3D_OK,
        "precondition: the conversion is supported",
    );
    let renderable = h.check_device_format(
        D3DFMT_X8R8G8B8,
        D3DUSAGE_RENDERTARGET,
        D3DRTYPE_SURFACE,
        D3DFMT_R5G6B5,
    ) == D3D_OK;
    let expected = if renderable {
        D3D_OK
    } else {
        D3DERR_NOTAVAILABLE
    };
    assert_eq!(
        h.check_device_type(D3DFMT_X8R8G8B8, D3DFMT_R5G6B5, true),
        expected,
        "windowed R5G6B5 backbuffer on an X8R8G8B8 display follows the render-target answer",
    );
    assert_eq!(
        h.check_device_type(D3DFMT_X8R8G8B8, D3DFMT_R5G6B5, false),
        D3DERR_NOTAVAILABLE,
        "fullscreen has no present conversion: the pair stays rejected",
    );
    // A conversion source that is not a render target (YUY2) is never a
    // backbuffer, windowed or not.
    assert_eq!(
        h.check_device_type(D3DFMT_X8R8G8B8, D3DFMT_YUY2, true),
        D3DERR_NOTAVAILABLE,
        "YUY2 converts but is not renderable, so it is no backbuffer",
    );
}

/// `CheckDeviceType` is the render-target answer and the conversion answer, for every pair.
///
/// The pairs are the four D3D9 display formats against the six back-buffer
/// formats. Windowed, a display format other than A2R10G10B10 takes a back
/// buffer that renders and converts to it. Fullscreen, one with modes takes a
/// back buffer that renders and is the same format, alpha aside.
#[test]
fn device_type_follows_the_format_queries_for_every_back_buffer_format() {
    let h = Harness::factory_only();
    let mut offered = 0;
    for (display, with_alpha, windowed_display) in [
        (D3DFMT_R5G6B5, D3DFMT_R5G6B5, true),
        (D3DFMT_X1R5G5B5, D3DFMT_A1R5G5B5, true),
        (D3DFMT_X8R8G8B8, D3DFMT_A8R8G8B8, true),
        (D3DFMT_A2R10G10B10, D3DFMT_A2R10G10B10, false),
    ] {
        let has_modes = h.adapter_mode_count(display) != 0;
        for back_buffer in [
            D3DFMT_R5G6B5,
            D3DFMT_X1R5G5B5,
            D3DFMT_A1R5G5B5,
            D3DFMT_X8R8G8B8,
            D3DFMT_A8R8G8B8,
            D3DFMT_A2R10G10B10,
        ] {
            let renders = h.check_device_format(
                display,
                D3DUSAGE_RENDERTARGET,
                D3DRTYPE_SURFACE,
                back_buffer,
            ) == D3D_OK;
            let converts = h.check_device_format_conversion(back_buffer, display) == D3D_OK;
            let same = back_buffer == display || back_buffer == with_alpha;
            for (windowed, expected) in [
                (true, windowed_display && renders && converts),
                (false, has_modes && renders && same),
            ] {
                assert_eq!(
                    h.check_device_type(display, back_buffer, windowed) == D3D_OK,
                    expected,
                    "display {display}, back buffer {back_buffer}, windowed {windowed}"
                );
                offered += u32::from(expected);
            }
        }
    }
    assert!(offered >= 4, "the 32-bit pair in both modes at least");
}

/// `YV12` and `NV12` answer as plain surfaces and as `StretchRect` sources, and as nothing else.
///
/// The surface answer holds without usage only, every texture-typed resource
/// answers no whatever the usage, and the conversion answer is yes for every
/// destination the device answers as a render target, since the decode runs in
/// the quad that draws into it; L8 is the exception and answers identity only.
#[test]
fn planar_yuv_is_a_plain_surface_and_a_conversion_source_only() {
    let h = Harness::factory_only();
    let check = |usage: u32, rtype: u32, format: u32| {
        h.check_device_format(D3DFMT_X8R8G8B8, usage, rtype, format)
    };
    for (format, name) in [(D3DFMT_YV12, "YV12"), (D3DFMT_NV12, "NV12")] {
        assert_eq!(
            check(0, D3DRTYPE_SURFACE, format),
            D3D_OK,
            "{name} is an offscreen plain surface format"
        );
        for usage in [
            D3DUSAGE_RENDERTARGET,
            D3DUSAGE_DEPTHSTENCIL,
            D3DUSAGE_QUERY_POSTPIXELSHADER_BLENDING,
            D3DUSAGE_RENDERTARGET | D3DUSAGE_QUERY_SRGBWRITE,
            D3DUSAGE_DYNAMIC,
            D3DUSAGE_AUTOGENMIPMAP,
            D3DUSAGE_QUERY_FILTER,
            D3DUSAGE_QUERY_SRGBREAD,
            D3DUSAGE_QUERY_VERTEXTEXTURE,
            D3DUSAGE_QUERY_WRAPANDMIP,
        ] {
            assert_eq!(
                check(usage, D3DRTYPE_SURFACE, format),
                D3DERR_NOTAVAILABLE,
                "{name} surface with usage {usage:#x}"
            );
        }
        for rtype in [
            D3DRTYPE_TEXTURE,
            D3DRTYPE_CUBETEXTURE,
            D3DRTYPE_VOLUME,
            D3DRTYPE_VOLUMETEXTURE,
        ] {
            for usage in [
                0,
                D3DUSAGE_DYNAMIC,
                D3DUSAGE_RENDERTARGET,
                D3DUSAGE_DEPTHSTENCIL,
                D3DUSAGE_AUTOGENMIPMAP,
                D3DUSAGE_QUERY_FILTER,
                D3DUSAGE_QUERY_SRGBREAD,
                D3DUSAGE_QUERY_VERTEXTEXTURE,
                D3DUSAGE_QUERY_WRAPANDMIP,
            ] {
                assert_eq!(
                    check(usage, rtype, format),
                    D3DERR_NOTAVAILABLE,
                    "{name} as resource type {rtype} with usage {usage:#x}"
                );
            }
        }

        // Every renderable destination except L8, which answers identity only.
        let mut converted = 0;
        for target in [
            D3DFMT_A8R8G8B8,
            D3DFMT_X8R8G8B8,
            D3DFMT_A8B8G8R8,
            D3DFMT_X8B8G8R8,
            D3DFMT_R5G6B5,
            D3DFMT_G16R16,
            D3DFMT_A16B16G16R16,
            D3DFMT_R16F,
            D3DFMT_G16R16F,
            D3DFMT_A16B16G16R16F,
            D3DFMT_R32F,
            D3DFMT_G32R32F,
            D3DFMT_A32B32G32R32F,
            D3DFMT_A2R10G10B10,
            D3DFMT_R8G8B8,
            D3DFMT_L8,
            D3DFMT_DXT1,
            D3DFMT_D24S8,
            D3DFMT_YUY2,
            D3DFMT_UYVY,
        ] {
            let converts = target != D3DFMT_L8
                && check(D3DUSAGE_RENDERTARGET, D3DRTYPE_SURFACE, target) == D3D_OK;
            converted += u32::from(converts);
            assert_eq!(
                h.check_device_format_conversion(format, target),
                if converts {
                    D3D_OK
                } else {
                    D3DERR_NOTAVAILABLE
                },
                "{name} -> {target:#x} converts where it renders, L8 aside ({converts})"
            );
            assert_eq!(
                h.check_device_format_conversion(target, format),
                D3DERR_NOTAVAILABLE,
                "{target:#x} -> {name}: nothing encodes into a planar surface"
            );
        }
        assert!(converted >= 2, "{name}: the 32-bit colour targets render");
        assert_eq!(
            h.check_device_format_conversion(format, D3DFMT_X8R8G8B8),
            D3D_OK,
            "{name} -> X8R8G8B8 is decoded by StretchRect"
        );
        assert_eq!(
            h.check_device_format_conversion(format, format),
            D3D_OK,
            "{name}: the identity row holds for every format"
        );
        for windowed in [true, false] {
            assert_eq!(
                h.check_device_type(D3DFMT_X8R8G8B8, format, windowed),
                D3DERR_NOTAVAILABLE,
                "{name} converts but is not renderable, so it is no backbuffer"
            );
        }
    }
    assert_eq!(
        h.check_device_format_conversion(D3DFMT_YV12, D3DFMT_NV12),
        D3DERR_NOTAVAILABLE,
        "one planar format does not convert into the other"
    );
    // The packed formats are plain surfaces and no texture: nothing decodes
    // them when they are sampled, so a texture answer would hand out raw
    // bytes. Their SCRATCH textures stay creatable, which is the runtime's
    // answer and not the device's.
    for format in [D3DFMT_YUY2, D3DFMT_UYVY] {
        assert_eq!(check(0, D3DRTYPE_TEXTURE, format), D3DERR_NOTAVAILABLE);
        assert_eq!(
            check(D3DUSAGE_DYNAMIC, D3DRTYPE_TEXTURE, format),
            D3DERR_NOTAVAILABLE
        );
        assert_eq!(check(0, D3DRTYPE_SURFACE, format), D3D_OK);
    }
}

#[test]
fn caps_leave_canmanageresource_clear() {
    let h = Harness::new();
    for (source, caps) in [
        ("IDirect3D9", h.device_caps()),
        ("IDirect3DDevice9", h.created_device_caps()),
    ] {
        assert_eq!(
            caps.caps2 & Caps2::CANMANAGERESOURCE.bits(),
            0,
            "{source}::GetDeviceCaps sets CANMANAGERESOURCE in {:#010x}",
            caps.caps2
        );
    }
}

#[test]
fn device_caps_are_sane() {
    let h = Harness::factory_only();
    let caps = h.device_caps();
    assert!(
        caps.max_texture_width >= 4096,
        "max texture width too small"
    );
    assert!(
        caps.max_texture_height >= 4096,
        "max texture height too small"
    );
    // VS/PS at least 2.0 (high byte = major version).
    assert!(
        (caps.vertex_shader_version >> 8) & 0xFF >= 2,
        "VS version < 2.0"
    );
    assert!(
        (caps.pixel_shader_version >> 8) & 0xFF >= 2,
        "PS version < 2.0"
    );
    assert_ne!(
        caps.dev_caps & DevCaps::HWRASTERIZATION.bits(),
        0,
        "hardware rasterization not advertised"
    );
    assert_ne!(
        caps.texture_caps & TextureCaps::CUBEMAP.bits(),
        0,
        "cube maps not advertised"
    );
    assert_ne!(
        caps.texture_caps & TextureCaps::MIPCUBEMAP.bits(),
        0,
        "mipmapped cube maps not advertised"
    );
    assert_eq!(
        caps.texture_caps & TextureCaps::RESTRICTIONS.bits(),
        0,
        "no texture-creation restriction is advertised"
    );
    assert!(caps.max_streams >= 1, "no vertex streams");
    // Indexed vertex blending: zero in MaxVertexBlendMatrixIndex reads as "no
    // indexed vertex blending on this device", and the palette has to hold at
    // least the matrices one vertex blends.
    assert_ne!(
        caps.max_vertex_blend_matrix_index, 0,
        "indexed vertex blending reported as absent"
    );
    assert!(
        caps.max_vertex_blend_matrix_index + 1 >= caps.max_vertex_blend_matrices,
        "world-matrix palette smaller than the per-vertex blend count"
    );
    // A 2.0+ device reports its SM2 sub-structs; all-zero reads as "no
    // ps_2_x profile" to engines of that era (3DMark05 refused to start).
    assert!(
        caps.ps20_caps.num_temps >= 12,
        "PS20Caps.NumTemps below the ps_2_0 floor"
    );
    assert!(
        caps.ps20_caps.num_instruction_slots >= 96,
        "PS20Caps.NumInstructionSlots below the ps_2_0 floor"
    );
    assert_ne!(caps.ps20_caps.caps, 0, "PS20Caps.Caps is empty");
    assert!(
        caps.vs20_caps.num_temps >= 12,
        "VS20Caps.NumTemps below the vs_2_0 floor"
    );
    assert_eq!(
        caps.cube_texture_filter_caps, caps.texture_filter_caps,
        "cube filter caps differ from the 2D ones"
    );
    assert_eq!(
        caps.volume_texture_filter_caps, caps.texture_filter_caps,
        "volume filter caps differ from the 2D ones"
    );
    assert_eq!(
        caps.volume_texture_address_caps, caps.texture_address_caps,
        "volume address caps differ from the 2D ones"
    );
    assert_ne!(
        caps.texture_caps & TextureCaps::VOLUMEMAP.bits(),
        0,
        "volume maps not advertised"
    );
    // Every honoured presentation interval is advertised; IMMEDIATE is a hard
    // requirement of 3DMark05's startup check.
    assert_ne!(
        caps.presentation_intervals & D3DPRESENT_INTERVAL_IMMEDIATE,
        0,
        "IMMEDIATE presentation interval not advertised"
    );
    assert_ne!(
        caps.presentation_intervals & D3DPRESENT_INTERVAL_ONE,
        0,
        "display-rate presentation interval not advertised"
    );
    for (interval, name) in DIVIDED_INTERVALS {
        assert_ne!(
            caps.presentation_intervals & interval,
            0,
            "{name} presentation interval not advertised"
        );
    }
    // Vertex texture fetch: the caps bit and the per-format probe must
    // agree, and both now advertise it (titles gate whole effect paths on
    // the pair).
    assert_ne!(
        caps.vertex_texture_filter_caps, 0,
        "VTF filter caps not advertised"
    );
    assert_eq!(
        h.check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_QUERY_VERTEXTEXTURE,
            D3DRTYPE_TEXTURE,
            D3DFMT_A8R8G8B8
        ),
        0,
        "QUERY_VERTEXTEXTURE denied despite VTF caps"
    );
}

#[test]
fn cooperative_level_ok() {
    let h = Harness::new();
    assert_eq!(
        h.test_cooperative_level(),
        0,
        "device should be cooperative"
    );
}

/// An x87 control word whose precision and rounding fields differ from a device's.
///
/// Extended precision and truncation, with every exception masked so the
/// harness's own x87 work cannot fault while it is in place.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const FOREIGN_X87_CONTROL_WORD: u16 = 0x0f7f;

/// The x87 control word a thread starts with.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const DEFAULT_X87_CONTROL_WORD: u16 = 0x027f;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn device_creation_sets_the_x87_control_word_unless_told_to_preserve_it() {
    use mtld3d_tests::{Factory, HarnessConfig};
    use mtld3d_types::{D3DCREATE_FPU_PRESERVE, D3DCREATE_HARDWARE_VERTEXPROCESSING};

    // A 32-bit device leaves single precision, round to nearest and every
    // exception masked; a 64-bit device leaves the word alone.
    let device_word = if cfg!(target_arch = "x86") {
        0x007f
    } else {
        FOREIGN_X87_CONTROL_WORD
    };
    let creates = [
        (Factory::Plain, "CreateDevice"),
        (Factory::ExtendedDeviceEx, "CreateDeviceEx"),
    ];
    let flag_cases = [
        (D3DCREATE_HARDWARE_VERTEXPROCESSING, device_word),
        (
            D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_FPU_PRESERVE,
            FOREIGN_X87_CONTROL_WORD,
        ),
    ];
    for (factory, create) in creates {
        for (behavior_flags, expected) in flag_cases {
            set_x87_control_word(FOREIGN_X87_CONTROL_WORD);
            let h = Harness::create(&HarnessConfig {
                behavior_flags,
                factory,
                ..HarnessConfig::default()
            });
            let after_create = x87_control_word();
            drop(h);
            let after_release = x87_control_word();
            set_x87_control_word(DEFAULT_X87_CONTROL_WORD);
            assert_eq!(
                after_create, expected,
                "{create} with flags {behavior_flags:#x} left control word {after_create:#06x}"
            );
            assert_eq!(
                after_release, expected,
                "releasing the device from {create} with flags {behavior_flags:#x} changed the \
                 control word to {after_release:#06x}"
            );
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn x87_control_word() -> u16 {
    let mut word: u16 = 0;
    // SAFETY: `fnstcw` stores the 16-bit control word through the pointer,
    // which names `word`, a live writable `u16`.
    unsafe {
        core::arch::asm!(
            "fnstcw word ptr [{}]",
            in(reg) &raw mut word,
            options(nostack, preserves_flags),
        );
    }
    word
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn set_x87_control_word(word: u16) {
    // SAFETY: `fldcw` reads the 16-bit control word from `word`, a live `u16`;
    // the callers' words mask every exception, so loading one raises none.
    unsafe {
        core::arch::asm!(
            "fldcw word ptr [{}]",
            in(reg) &raw const word,
            options(nostack, readonly, preserves_flags),
        );
    }
}

#[test]
fn reset_rejects_outstanding_default_pool_resources() {
    // D3D9 rejects Reset while the app still references a D3DPOOL_DEFAULT
    // resource or an implicit surface, and TestCooperativeLevel reports
    // DEVICENOTRESET until a later Reset succeeds.
    let h = Harness::new();
    let vb = h.create_vertex_buffer(64, 0, D3DFVF_XYZ, D3DPOOL_DEFAULT);
    assert_eq!(
        h.reset(640, 480),
        D3DERR_INVALIDCALL,
        "a referenced DEFAULT-pool vertex buffer blocks Reset"
    );
    assert_eq!(
        h.test_cooperative_level(),
        D3DERR_DEVICENOTRESET,
        "a failed Reset latches DEVICENOTRESET"
    );
    drop(vb);
    assert_eq!(h.reset(640, 480), D3D_OK, "Reset succeeds once released");
    assert_eq!(
        h.test_cooperative_level(),
        D3D_OK,
        "a successful Reset clears the latch"
    );

    let backbuffer = h.back_buffer(0);
    assert_eq!(
        h.reset(640, 480),
        D3DERR_INVALIDCALL,
        "a held implicit back buffer blocks Reset"
    );
    drop(backbuffer);
    assert_eq!(h.reset(640, 480), D3D_OK, "Reset succeeds once released");

    // Other pools never block, and neither does the device's own binding of
    // a DEFAULT resource the app has released.
    let managed = h.create_vertex_buffer(64, 0, D3DFVF_XYZ, D3DPOOL_MANAGED);
    let sysmem = h.create_offscreen_plain_surface(16, 16, D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM);
    let bound = h.create_texture(16, 16, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT);
    assert_eq!(h.set_texture(0, &bound), 0);
    drop(bound);
    assert_eq!(
        h.reset(640, 480),
        D3D_OK,
        "MANAGED / SYSTEMMEM resources and device-held bindings do not block Reset"
    );
    drop(managed);
    drop(sysmem);
}

/// An open `BeginStateBlock` recording never blocks `Reset`, and `Reset` ends it.
///
/// A Reset with well-formed parameters drops the recording before it looks
/// for outstanding references, so a `D3DPOOL_DEFAULT` buffer recorded into it
/// and then released by the application is gone by the time it looks, and
/// even a Reset an application reference rejects leaves no recording open:
/// the next `BeginStateBlock` starts a new one.
#[test]
fn reset_ends_an_open_recording_and_is_not_blocked_by_it() {
    let h = Harness::new();
    let vb = h.create_vertex_buffer(64, 0, D3DFVF_XYZ, D3DPOOL_DEFAULT);
    assert_eq!(h.begin_state_block(), D3D_OK, "BeginStateBlock");
    assert_eq!(
        h.set_stream_source(0, &vb, 0, 12),
        D3D_OK,
        "SetStreamSource while recording"
    );
    drop(vb);
    assert_eq!(
        h.reset(640, 480),
        D3D_OK,
        "a released DEFAULT-pool buffer an open recording holds does not block Reset"
    );
    assert_eq!(
        h.begin_state_block(),
        D3D_OK,
        "the Reset ended the open recording"
    );
    drop(h.end_state_block());

    let held = h.create_vertex_buffer(64, 0, D3DFVF_XYZ, D3DPOOL_DEFAULT);
    assert_eq!(h.begin_state_block(), D3D_OK, "BeginStateBlock");
    assert_eq!(
        h.reset(640, 480),
        D3DERR_INVALIDCALL,
        "a DEFAULT-pool buffer the application holds blocks Reset"
    );
    assert_eq!(
        h.begin_state_block(),
        D3D_OK,
        "the rejected Reset still ended the open recording"
    );
    drop(h.end_state_block());
    drop(held);
    assert_eq!(h.reset(640, 480), D3D_OK, "Reset succeeds once released");
}

/// A state block that holds a `D3DPOOL_DEFAULT` resource keeps `Reset` rejected.
///
/// A `D3DSBT_ALL` block captures the bound buffer or texture and keeps it
/// alive after the device unbinds it and the application releases its own
/// reference, so the resource is still outstanding: `Reset` fails while the
/// block lives and succeeds once the block is released. The device's own
/// binding is not what blocks, since it is gone before the `Reset`.
#[test]
fn reset_is_rejected_while_a_state_block_holds_a_default_pool_resource() {
    let h = Harness::new();
    for what in ["vertex buffer", "texture"] {
        let block = if what == "vertex buffer" {
            let vb = h.create_vertex_buffer(64, 0, D3DFVF_XYZ, D3DPOOL_DEFAULT);
            assert_eq!(
                h.set_stream_source(0, &vb, 0, 12),
                D3D_OK,
                "SetStreamSource"
            );
            let block = h.create_state_block(D3DSBT_ALL);
            assert_eq!(
                h.set_stream_source_null(0, 0, 0),
                D3D_OK,
                "unbind the stream"
            );
            block
        } else {
            let tex = h.create_texture(16, 16, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT);
            assert_eq!(h.set_texture(0, &tex), D3D_OK, "SetTexture");
            let block = h.create_state_block(D3DSBT_ALL);
            assert_eq!(h.clear_texture(0), D3D_OK, "unbind the texture");
            block
        };
        assert_eq!(
            h.reset(640, 480),
            D3DERR_INVALIDCALL,
            "a {what} only a state block holds still blocks Reset"
        );
        drop(block);
        assert_eq!(
            h.reset(640, 480),
            D3D_OK,
            "Reset succeeds once the block holding the {what} is released"
        );
    }
}

/// A state block holding a released, unbound `D3DPOOL_DEFAULT` texture.
fn block_holding_a_released_texture(h: &Harness) -> StateBlock<'_> {
    let tex = h.create_texture(16, 16, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT);
    assert_eq!(h.set_texture(0, &tex), D3D_OK, "SetTexture");
    let block = h.create_state_block(D3DSBT_ALL);
    assert_eq!(h.clear_texture(0), D3D_OK, "unbind the texture");
    block
}

/// A public reference to a texture a state block holds leaves it outstanding for `Reset` once.
///
/// The texture counts as outstanding while the application or a state block
/// holds it, whichever let go last. A `GetTexture` reference taken and given
/// back while the block holds it leaves the block's hold alone, so `Reset`
/// stays rejected until the block is released. One that outlives the block
/// keeps `Reset` rejected after the block is gone, and releasing it is what
/// lets `Reset` through: neither hand-over leaves the texture counted twice
/// or not at all.
#[test]
fn reset_counts_a_held_texture_once_across_public_references() {
    let h = Harness::new();
    let block = block_holding_a_released_texture(&h);
    assert_eq!(block.apply(), D3D_OK, "Apply binds the held texture");
    drop(Texture::from_raw(h.texture_raw(0)));
    assert_eq!(
        h.reset(640, 480),
        D3DERR_INVALIDCALL,
        "a GetTexture reference given back leaves the block's hold in place"
    );
    drop(block);
    assert_eq!(
        h.reset(640, 480),
        D3D_OK,
        "Reset succeeds once the block is released"
    );

    let block = block_holding_a_released_texture(&h);
    assert_eq!(block.apply(), D3D_OK, "Apply binds the held texture");
    let held = Texture::from_raw(h.texture_raw(0));
    drop(block);
    assert_eq!(
        h.reset(640, 480),
        D3DERR_INVALIDCALL,
        "the application's GetTexture reference outlives the block and blocks Reset"
    );
    drop(held);
    assert_eq!(
        h.reset(640, 480),
        D3D_OK,
        "Reset succeeds once the application releases the texture"
    );
}

/// A `Reset` an outstanding resource rejects still restores the state defaults.
///
/// D3D9 resets the device state before it checks for outstanding resources,
/// so after a rejected `Reset` every getter reports what a successful one
/// would: render, sampler and stage states, the world transform and the
/// viewport at their defaults, no texture, stream, index buffer or
/// declaration bound, render target 0 on the back buffer with the other
/// slots empty, and the implicit depth surface back after an explicit
/// unbind. The frame in flight follows the defaults as well: a `Clear` after
/// the rejection lands on the back buffer and leaves the render target the
/// application had bound with what it held.
#[test]
fn rejected_reset_restores_the_state_defaults() {
    const GREEN: u32 = 0xFF00_FF00;
    const RED: u32 = 0xFFFF_0000;
    let h = Harness::with_depth();
    // The held DEFAULT-pool render target is what rejects the Reset.
    let target = h.create_render_target(64, 64, D3DFMT_A8R8G8B8);
    let second = h.create_render_target(64, 64, D3DFMT_A8R8G8B8);
    assert_eq!(h.set_render_target(0, &target), D3D_OK, "bind target 0");
    assert_eq!(h.set_render_target(1, &second), D3D_OK, "bind target 1");
    assert_eq!(h.clear_target(GREEN), D3D_OK, "clear the bound targets");
    assert_eq!(h.clear_depth_stencil_surface(), D3D_OK, "unbind the depth");
    let tex = h.create_texture(16, 16, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    assert_eq!(h.set_texture(0, &tex), D3D_OK, "SetTexture");
    let vb = h.create_vertex_buffer(64, 0, D3DFVF_XYZ, D3DPOOL_MANAGED);
    assert_eq!(
        h.set_stream_source(0, &vb, 0, 12),
        D3D_OK,
        "SetStreamSource"
    );
    let ib = h.create_index_buffer(64, 0, D3DFMT_INDEX16, D3DPOOL_MANAGED);
    assert_eq!(h.set_indices(&ib), D3D_OK, "SetIndices");
    assert_eq!(h.set_fvf(D3DFVF_XYZ), D3D_OK, "SetFVF");
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), D3D_OK);
    assert_eq!(
        h.set_sampler_state(0, D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP),
        D3D_OK
    );
    assert_eq!(
        h.set_texture_stage_state(0, D3DTSS_COLOROP, D3DTOP_SELECTARG1),
        D3D_OK
    );
    let world: [f32; 16] = core::array::from_fn(|i| if i % 5 == 0 { 2.0 } else { 0.0 });
    assert_eq!(h.set_transform(D3DTS_WORLD, &world), D3D_OK);
    let custom = D3DVIEWPORT9 {
        x: 8,
        y: 8,
        width: 32,
        height: 32,
        min_z: 0.25,
        max_z: 0.75,
    };
    assert_eq!(h.set_viewport(&custom), D3D_OK);

    assert_eq!(
        h.reset(640, 480),
        D3DERR_INVALIDCALL,
        "a held DEFAULT-pool render target blocks Reset"
    );
    assert_eq!(h.test_cooperative_level(), D3DERR_DEVICENOTRESET);

    assert_eq!(h.render_state(D3DRS_LIGHTING), 1, "LIGHTING default");
    assert_eq!(
        h.sampler_state(0, D3DSAMP_ADDRESSU),
        D3DTADDRESS_WRAP,
        "ADDRESSU default"
    );
    assert_eq!(
        h.texture_stage_state(0, D3DTSS_COLOROP),
        D3DTOP_MODULATE,
        "stage-0 COLOROP default"
    );
    let identity: [f32; 16] = core::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    assert_eq!(
        h.transform(D3DTS_WORLD).map(f32::to_bits),
        identity.map(f32::to_bits),
        "world transform default"
    );
    let vp = h.viewport();
    assert_eq!(
        (vp.x, vp.y, vp.width, vp.height),
        (0, 0, 640, 480),
        "viewport covers the back buffer"
    );
    assert_eq!(
        (vp.min_z.to_bits(), vp.max_z.to_bits()),
        (0.0_f32.to_bits(), 1.0_f32.to_bits()),
        "viewport depth range default"
    );
    assert!(h.texture_raw(0).is_null(), "stage-0 texture unbound");
    let (hr, stream, _, _) = h.get_stream_source(0);
    assert_eq!(hr, D3D_OK, "GetStreamSource");
    assert!(stream.is_none(), "stream 0 unbound");
    let (hr, bound_ib) = h.get_indices();
    assert_eq!(hr, D3D_OK, "GetIndices");
    assert!(bound_ib.is_none(), "index buffer unbound");
    assert!(
        h.vertex_declaration_raw().is_null(),
        "vertex declaration unbound"
    );
    assert_eq!(h.fvf(), 0, "no FVF");
    {
        let rt0 = h.render_target(0);
        let back_buffer = h.back_buffer(0);
        assert_eq!(
            rt0.as_ptr(),
            back_buffer.as_ptr(),
            "render target 0 is the back buffer"
        );
    }
    let (hr, rt1) = h.render_target_hr(1);
    assert_eq!(hr, D3DERR_NOTFOUND, "render target 1 unbound");
    assert!(rt1.is_none());
    let (hr, depth) = h.depth_stencil_surface_hr();
    assert_eq!(hr, D3D_OK, "the implicit depth surface is bound again");
    assert!(depth.is_some());
    drop(depth);

    assert_eq!(
        h.clear_target(RED),
        D3D_OK,
        "Clear after the rejected Reset"
    );
    assert_pixel_eq(
        h.read_pixel(320, 240),
        RED,
        "the Clear reaches the back buffer",
    );
    let (hr, desc) = target.desc();
    assert_eq!(hr, D3D_OK, "GetDesc of the formerly bound target");
    let sysmem = h.create_offscreen_plain_surface(
        desc.width,
        desc.height,
        D3DFMT_A8R8G8B8,
        D3DPOOL_SYSTEMMEM,
    );
    assert_eq!(
        h.get_render_target_data_hr(&target, &sysmem),
        D3D_OK,
        "read back the formerly bound target"
    );
    let held = {
        let locked = sysmem.lock_rect(D3DLOCK_READONLY);
        let pitch_px = locked.pitch().cast_unsigned() / 4;
        let idx = (32 * pitch_px + 32) as usize;
        locked.as_u32(idx + 1)[idx]
    };
    assert_pixel_eq(held, GREEN, "the formerly bound target keeps its contents");

    drop(sysmem);
    drop(target);
    drop(second);
    assert_eq!(
        h.reset(640, 480),
        D3D_OK,
        "Reset succeeds once the targets are released"
    );
    drop(tex);
    drop(vb);
    drop(ib);
}

#[test]
fn reset_bad_dims_rejected() {
    let h = Harness::new();
    // A *fullscreen* Reset must carry explicit dimensions — zero dims are
    // rejected. (A windowed zero-dimension Reset instead resolves against the
    // device window's client rect and succeeds, matching D3D9, so it is NOT a
    // rejection path.)
    let mut pp = D3DPRESENT_PARAMETERS {
        back_buffer_width: 0,
        back_buffer_height: 0,
        back_buffer_format: 0,
        back_buffer_count: 1,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        swap_effect: D3DSWAPEFFECT_DISCARD,
        device_window: 0,
        windowed: 0,
        enable_auto_depth_stencil: 0,
        auto_depth_stencil_format: 0,
        flags: 0,
        full_screen_refresh_rate_in_hz: 0,
        presentation_interval: 0,
    };
    // The parameters pass the swap-effect, count and interval checks, so the
    // rejection still ends an open recording.
    assert_eq!(h.begin_state_block(), D3D_OK, "BeginStateBlock");
    assert_eq!(
        h.reset_params(&mut pp),
        D3DERR_INVALIDCALL,
        "fullscreen 0x0 Reset must be INVALIDCALL"
    );
    assert_eq!(
        h.begin_state_block(),
        D3D_OK,
        "the rejected Reset ended the open recording"
    );
    drop(h.end_state_block());
}

#[test]
fn reset_same_size_restores_state_defaults() {
    let h = Harness::new();

    // Pollute device state, then confirm the writes stuck.
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0);
    let custom = D3DVIEWPORT9 {
        x: 100,
        y: 50,
        width: 200,
        height: 150,
        min_z: 0.25,
        max_z: 0.75,
    };
    assert_eq!(h.set_viewport(&custom), 0);
    assert_eq!(
        h.render_state(D3DRS_LIGHTING),
        0,
        "LIGHTING write should stick"
    );
    assert_eq!(h.viewport().x, 100, "viewport write should stick");

    assert_eq!(h.reset(640, 480), 0, "same-size Reset must succeed");

    // State back to D3D9 defaults.
    assert_eq!(
        h.render_state(D3DRS_LIGHTING),
        1,
        "LIGHTING default after Reset"
    );
    assert_eq!(
        h.render_state(D3DRS_FILLMODE),
        D3DFILL_SOLID,
        "FILLMODE default after Reset"
    );
    let vp = h.viewport();
    assert_eq!(
        (vp.x, vp.y, vp.width, vp.height),
        (0, 0, 640, 480),
        "viewport reset to full target"
    );
    assert_eq!(
        vp.min_z.to_bits(),
        0.0_f32.to_bits(),
        "viewport min_z default"
    );
    assert_eq!(
        vp.max_z.to_bits(),
        1.0_f32.to_bits(),
        "viewport max_z default"
    );
    assert!(
        h.texture_raw(0).is_null(),
        "stage-0 texture unbound after Reset"
    );

    // Device still renders after Reset (backbuffer recreated).
    let red = 0xFFFF_0000;
    h.render_once(red, |_| {});
    assert_pixel_eq(h.read_pixel(320, 240), red, "renders after Reset");
}

#[test]
fn reset_clears_scene_state() {
    let h = Harness::new();

    // A normal pair still works — the scene flag tracks Begin/End correctly.
    assert_eq!(h.begin_scene(), 0, "BeginScene must succeed");
    assert_eq!(h.end_scene(), 0, "EndScene must succeed");

    // Reset abandons an open scene: the following EndScene has no matching
    // BeginScene and must fail.
    assert_eq!(h.begin_scene(), 0, "BeginScene before Reset");
    assert_eq!(h.reset(640, 480), 0, "same-size Reset must succeed");
    assert_eq!(
        h.end_scene(),
        D3DERR_INVALIDCALL,
        "EndScene after Reset must be INVALIDCALL"
    );
}

/// The name the workload child of `reset_flips_the_presentation_interval` runs under.
const PACING_CHILD_NAME: &str = "presentation-interval.exe";

#[test]
fn reset_flips_the_presentation_interval() {
    if running_as(PACING_CHILD_NAME) {
        presentation_interval_workload();
        return;
    }
    // Which Present carried the pacing is read out of the process log, and
    // every Reset of every test running beside this one writes a line of its
    // own into the suite's. The workload therefore runs in a process of its
    // own, alone in its log directory, so the lines there are its device's.
    run_in_private_log_child(PACING_CHILD_NAME, PRIVATE_LOG_FILTER);
}

/// The intervals that pace at the refresh rate over two, three and four.
const DIVIDED_INTERVALS: [(u32, &str); 3] = [
    (D3DPRESENT_INTERVAL_TWO, "TWO"),
    (D3DPRESENT_INTERVAL_THREE, "THREE"),
    (D3DPRESENT_INTERVAL_FOUR, "FOUR"),
];

#[test]
fn a_divided_presentation_interval_survives_reset() {
    let h = Harness::new();
    for (interval, name) in DIVIDED_INTERVALS {
        let mut pp = windowed_params(h.hwnd(), 640, 480);
        pp.presentation_interval = interval;
        assert_eq!(h.reset_params(&mut pp), D3D_OK, "Reset to {name}");
        assert_eq!(
            pp.presentation_interval, interval,
            "Reset rewrote the {name} interval it was handed"
        );
        let (hr, reported) = h.implicit_swapchain().present_parameters();
        assert_eq!(hr, D3D_OK, "GetPresentParameters after the Reset to {name}");
        assert_eq!(
            reported.presentation_interval, interval,
            "the swap chain reports another interval than {name}"
        );
        assert_eq!(h.present(), D3D_OK, "the present that carries {name}");
    }
    let mut pp = windowed_params(h.hwnd(), 640, 480);
    pp.presentation_interval = D3DPRESENT_INTERVAL_ONE;
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "Reset back to ONE");
    let (hr, reported) = h.implicit_swapchain().present_parameters();
    assert_eq!(hr, D3D_OK, "GetPresentParameters after the Reset to ONE");
    assert_eq!(
        reported.presentation_interval, D3DPRESENT_INTERVAL_ONE,
        "the swap chain kept a divided interval past the Reset to ONE"
    );
}

/// The name the workload child of `reset_to_a_divided_interval_moves_the_ceiling` runs under.
const CEILING_CHILD_NAME: &str = "presentation-ceiling.exe";

#[test]
fn reset_to_a_divided_interval_moves_the_ceiling() {
    if running_as(CEILING_CHILD_NAME) {
        presentation_ceiling_workload();
        return;
    }
    // Read out of the process log like the flip above, so it runs the same
    // way: in a process of its own, alone in its log directory.
    run_in_private_log_child(CEILING_CHILD_NAME, PRIVATE_LOG_FILTER);
}

/// Reset from `ONE` through every divided interval and back, one Present after each.
///
/// A flip between `ONE` and a divided interval keeps the vsync request and
/// moves the frame-rate ceiling alone, so a Reset path that compared the
/// request would send nothing. Each Present here has to write one line, and
/// the ceiling it names is the refresh rate `GetDisplayMode` reports over the
/// interval's count, rounded up. The suite configures no `present.maxFps`, so
/// the Reset back to `ONE` names no ceiling at all, and a windowed device
/// names no mode rate.
fn presentation_ceiling_workload() {
    let h = Harness::new();
    assert_eq!(h.present(), D3D_OK, "a present at the created interval");
    let mut mode = D3DDISPLAYMODE {
        width: 0,
        height: 0,
        refresh_rate: 0,
        format: 0,
    };
    assert_eq!(h.display_mode(&mut mode), D3D_OK, "GetDisplayMode");
    assert_ne!(mode.refresh_rate, 0, "the reported mode carries a rate");

    let mut expected = Vec::new();
    for ((interval, name), count) in DIVIDED_INTERVALS.into_iter().zip(2_u32..) {
        let mut pp = windowed_params(h.hwnd(), 640, 480);
        pp.presentation_interval = interval;
        assert_eq!(h.reset_params(&mut pp), D3D_OK, "Reset to {name}");
        assert_eq!(h.present(), D3D_OK, "the present that carries {name}");
        expected.push(("on".to_owned(), mode.refresh_rate.div_ceil(count), 0));
        await_repacings(&expected);
    }
    let mut pp = windowed_params(h.hwnd(), 640, 480);
    pp.presentation_interval = D3DPRESENT_INTERVAL_ONE;
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "Reset back to ONE");
    assert_eq!(h.present(), D3D_OK, "the present that carries ONE");
    expected.push(("on".to_owned(), 0, 0));
    await_repacings(&expected);
}

/// Wait until the process log carries exactly the re-pacings `expected`, oldest first.
///
/// Each entry is the vsync state, the ceiling and the mode rate in Hz of one
/// line. The wait is the one `await_pacing` documents.
pub fn await_repacings(expected: &[(String, u32, u32)]) {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let logged = logged_repacings();
        if logged == expected {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the layer was re-paced {logged:?}, expected {expected:?}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The vsync state, ceiling and mode rate of every re-pacing this process logged, oldest first.
///
/// A layer under `present.clock` adds `, clock N` after the mode rate, which
/// is not read here.
fn logged_repacings() -> Vec<(String, u32, u32)> {
    logged_lines("re-paced (vsync ")
        .iter()
        .map(|line| {
            let fields = line
                .split_once("re-paced (vsync ")
                .and_then(|(_, rest)| rest.split_once(", maxFps "))
                .and_then(|(vsync, rest)| {
                    let (ceiling, rest) = rest.split_once(", modeHz ")?;
                    let mode = rest.split([',', ')']).next().unwrap_or_default().trim();
                    Some((vsync.to_owned(), ceiling.parse().ok()?, mode.parse().ok()?))
                });
            fields.unwrap_or_else(|| {
                panic!("a re-paced line without vsync, maxFps and modeHz: {line}")
            })
        })
        .collect()
}

/// Whether this process is the copy of the test executable named `child_name`.
pub fn running_as(child_name: &str) -> bool {
    std::env::current_exe()
        .expect("resolve test executable")
        .file_name()
        .is_some_and(|name| name == child_name)
}

/// The log filter a workload child runs under unless it needs more: unix-side info records.
pub const PRIVATE_LOG_FILTER: &str = "warn,mtld3d::unix=info";

/// The filter of a child that counts its drawables: the present target's debug lines too.
pub const DRAWABLE_LOG_FILTER: &str = "warn,mtld3d::unix=info,mtld3d::unix::present=debug";

/// The entry that has the presenter acquire drawables for the suite's hidden windows.
///
/// A present into an occluded window skips `nextDrawable` otherwise, so the
/// call and everything it reaches would never run under the suite's Main
/// Thread Checker here; on a machine whose windows turn visible it runs
/// either way.
pub const PRESENT_OCCLUDED: &str = "debug.presentOccluded=true";

/// How long one `nextDrawable` may wait before it gives up and drops the frame.
///
/// The layer allows the timeout (`allowsNextDrawableTimeout`, set at
/// attach), which `CAMetalLayer` documents as one second.
pub const DRAWABLE_TIMEOUT: Duration = Duration::from_secs(1);

/// Wait until the presenter has acquired `expected` drawables for `hwnd`, and hand the lines back.
///
/// The presenter logs one line per drawable under [`DRAWABLE_LOG_FILTER`], so
/// a test that counts them knows its presents reached `nextDrawable` rather
/// than being skipped, and cannot pass without running that call. The bound
/// leaves every one of them its whole [`DRAWABLE_TIMEOUT`] on top of the
/// usual ten seconds, so a runner whose hidden windows vend drawables slowly
/// but do vend them passes; a drawable that never comes drops its frame and
/// fails the count.
pub fn await_acquired_drawables(hwnd: usize, expected: usize) -> Vec<String> {
    let wait = DRAWABLE_TIMEOUT * u32::try_from(expected).expect("a drawable count fits u32");
    await_logged_lines_within(
        &format!("drawable acquired on window {hwnd:#x} for"),
        expected,
        Duration::from_secs(10) + wait,
    )
}

/// Run the calling test in a copy of this executable named `child_name`, alone in a log directory.
///
/// The copy logs under `filter` whatever the suite's filter is, and the
/// layer writes its log into a directory only that process uses, so a test
/// that reads its own process log reads its device's lines and nobody
/// else's. The copy runs the test this thread runs ([`current_test_path`]),
/// which picks its workload by the copy's name. Panics with the child's
/// output when the child fails or does not report exactly one test passed.
pub fn run_in_private_log_child(child_name: &str, filter: &str) {
    run_in_private_log_child_with(child_name, filter, "");
}

/// [`run_in_private_log_child`] with `entries` added to the child's configuration.
///
/// `entries` are `key=value` entries, `;`-separated, for every interface the
/// child creates; empty adds none.
pub fn run_in_private_log_child_with(child_name: &str, filter: &str, entries: &str) {
    let child = spawn_private_log_child(child_name, filter, entries);
    let output = child.output();
    assert!(
        output.status.success(),
        "workload child {child_name} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_child_passed_one_test(output, child_name);
    child.remove();
}

/// The turn of a test whose child hands the GPU many buffers in one frame.
///
/// Held by the suite's process while the child runs, so no two such children
/// load the GPU at once.
pub fn buffer_burst_turn() -> MutexGuard<'static, ()> {
    /// The GPU is one for the whole process, and the tests that take turns share no object.
    ///
    /// A failed test ends the process, so no turn is lost.
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A workload child that has ended, with the private directory it logged into.
///
/// The child's log is kept in this process's log directory from the moment
/// the child ends ([`KeptChildLogs`]). [`Self::remove`] takes the copy and
/// the private directory away once every check has passed.
pub struct PrivateLogChild {
    /// The child's exit status and captured streams.
    output: std::process::Output,
    /// The directory only the child logged into.
    dir: std::path::PathBuf,
    /// The copies of the child's logs in this process's log directory.
    kept: KeptChildLogs,
}

/// The copies of a workload child's logs in this process's log directory, until its checks pass.
///
/// A child logs into a directory of its own, which no run collects. A
/// failed check ends this process at once (the harness's panic hook), and
/// nothing after it runs, so the copy is made the moment the child ends,
/// before any check, and [`Self::remove`] takes it away after the last one:
/// a test that fails leaves its child's log in the directory a run collects,
/// the `e2e-logs-<leg>` artifact on CI and `mtld3d-logs` beside the test
/// executable locally.
pub struct KeptChildLogs {
    /// The copies' paths.
    copies: Vec<std::path::PathBuf>,
}

impl PrivateLogChild {
    /// The child's exit status and captured streams.
    pub const fn output(&self) -> &std::process::Output {
        &self.output
    }

    /// The directory the child's log is in.
    pub const fn dir(&self) -> &std::path::PathBuf {
        &self.dir
    }

    /// Remove the private directory and the kept copies, for a child whose test passed.
    pub fn remove(self) {
        std::fs::remove_dir_all(self.dir()).expect("remove the child's private directory");
        self.kept.remove();
    }
}

impl KeptChildLogs {
    /// Copy the logs a workload child left in `dir` into this process's log directory.
    ///
    /// A copy is `<test>.<log stem>.layer-log`, the test's path with `.` for
    /// `::` (no Windows file name holds a `:`) and the child's own log name
    /// without its `.log`, which names the child's executable and pid. The
    /// extension is the one the e2e runner gives the layer log of a process
    /// that failed: CI uploads it, the runner keeps the newest ten, and the
    /// layer's retention, which reads only `<exe>-<pid>.log` names, leaves it
    /// alone. A `dir` the child never created, since it logged nothing,
    /// keeps nothing.
    pub fn of(dir: &std::path::Path) -> Self {
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Self { copies: Vec::new() };
            }
            Err(error) => panic!("read the child's log directory {}: {error}", dir.display()),
        };
        let logs = log_directory();
        std::fs::create_dir_all(&logs).expect("create this process's log directory");
        let test = current_test_path().replace("::", ".");
        let copies = entries
            .map(|entry| entry.expect("read a directory entry").path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "log"))
            .map(|log| {
                let stem = log
                    .file_stem()
                    .expect("a log file has a name")
                    .to_string_lossy();
                let kept = logs.join(format!("{test}.{stem}.layer-log"));
                std::fs::copy(&log, &kept).expect("copy the child's log into the log directory");
                kept
            })
            .collect();
        Self { copies }
    }

    /// Remove the copies, for a child whose checks passed.
    pub fn remove(self) {
        for copy in &self.copies {
            std::fs::remove_file(copy).expect("remove the kept copy of the child's log");
        }
    }
}

/// Run the calling test as [`run_in_private_log_child_with`] does, and hand the ended child back.
///
/// The child's log lands in its private directory, which the caller removes
/// with [`PrivateLogChild::remove`] after its last check. Nothing here
/// judges the child's exit, so a test whose child is meant to die reads what
/// it left behind; the child has to have started the one test, which
/// libtest reports before it runs it.
pub fn spawn_private_log_child(child_name: &str, filter: &str, entries: &str) -> PrivateLogChild {
    let test = current_test_path();
    let _factory = Harness::factory_only();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock follows Unix epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "{}-{}-{stamp}",
        child_name.trim_end_matches(".exe"),
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("create the child's private directory");
    let child = copy_test_executable(&dir, child_name).expect("copy the workload executable");
    let mut command = std::process::Command::new(&child);
    command.args(["--exact", &test, "--nocapture"]);
    // The workloads consume unix-side records even when the suite disables
    // them. The unix side takes the PE side's filter, so one variable covers
    // both.
    command.env("RUST_LOG", filter);
    // A run that collects its logs from one directory (`LOG_DIR`, which every
    // CI leg sets) carries `log.dir` in the suite-wide configuration, and a
    // child that inherited it would write into that shared directory. So the
    // child is handed the private directory instead, always, and the run here
    // takes the same path CI takes. The parser keeps everything after the
    // entry's first `=`, so the path stands as long as it carries no `;`.
    let mut config = format!("log.dir={}", dir.display());
    if !entries.is_empty() {
        config = format!("{entries};{config}");
    }
    let (output, kept) = run_child_keeping_logs(&mut command, &config, &dir, child_name);
    assert_child_started_one_test(&output, child_name);
    PrivateLogChild { output, dir, kept }
}

/// Run a workload child to its end, keep the logs it left in `logs`, and hand back its output.
///
/// The logs are kept ([`KeptChildLogs`]) before anything judges the child,
/// and the caller removes them after its last check. A child that outlives
/// [`CHILD_BOUND`] is killed ([`run_child`]) and fails the calling test with
/// the bound and the kept logs named, while the runner still has this
/// process. `child` names the child in a failure.
pub fn run_child_keeping_logs(
    command: &mut std::process::Command,
    entries: &str,
    logs: &std::path::Path,
    child: &str,
) -> (std::process::Output, KeptChildLogs) {
    let end = run_child(command, entries);
    let kept = KeptChildLogs::of(logs);
    match end.unwrap_or_else(|error| panic!("run the workload child {child}: {error}")) {
        ChildEnd::Exited(output) => (output, kept),
        ChildEnd::Killed(output) => panic!(
            "workload child {child} did not end within {CHILD_BOUND:?} and was killed; its log is \
             kept as {:?}\n{}\n{}",
            kept.copies,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ),
    }
}

/// Flip `PresentationInterval` twice, one Present after each Reset.
///
/// A Reset queues the new pacing, and the first Present after it is the one
/// that carries it to the layer, which re-derives the present throttle off
/// the panel's cadence. Nothing but that Present submits a frame here, so a
/// pacing that rode the frame after it would leave the log short. A Reset
/// that names the interval the device is already running on sends nothing at
/// all, since the layer would be written the pacing it holds. That is pinned
/// by what the log does *not* gain, which the flip at the end turns into an
/// equality: the encoder writes the lines in frame order, so a line that
/// Reset should not have produced would sit ahead of the flip's.
fn presentation_interval_workload() {
    let h = Harness::new();
    assert_eq!(
        h.present(),
        D3D_OK,
        "a present at the interval the device was created with"
    );
    let mut pp = windowed_params(h.hwnd(), 640, 480);
    pp.presentation_interval = D3DPRESENT_INTERVAL_IMMEDIATE;
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "Reset to IMMEDIATE");
    assert_eq!(h.present(), D3D_OK, "the present that carries IMMEDIATE");
    await_pacing(&["off"]);
    let mut pp = windowed_params(h.hwnd(), 640, 480);
    pp.presentation_interval = D3DPRESENT_INTERVAL_ONE;
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "Reset back to ONE");
    assert_eq!(h.present(), D3D_OK, "the present that carries ONE");
    await_pacing(&["off", "on"]);

    // The layer holds ONE. A Reset that asks for it again is a Reset the
    // pacing path has no work for, and the Present after it carries none.
    let mut pp = windowed_params(h.hwnd(), 640, 480);
    pp.presentation_interval = D3DPRESENT_INTERVAL_ONE;
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "Reset at the same interval"
    );
    assert_eq!(
        h.present(),
        D3D_OK,
        "the present after the same-interval Reset"
    );

    // A real flip still goes out, and it is the only line the Reset above
    // leaves room for.
    let mut pp = windowed_params(h.hwnd(), 640, 480);
    pp.presentation_interval = D3DPRESENT_INTERVAL_IMMEDIATE;
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "Reset to IMMEDIATE again");
    assert_eq!(
        h.present(),
        D3D_OK,
        "the present that carries IMMEDIATE again"
    );
    await_pacing(&["off", "on", "off"]);
}

/// Wait until the process log carries exactly `expected`, oldest line first.
///
/// The encoder thread is what sends the pacing across, so the line lands a
/// moment after the Present that carried it returns. Nothing else in the
/// workload submits a frame, so a run that never reaches `expected` has left
/// the pacing on a frame that was not sent.
fn await_pacing(expected: &[&str]) {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let logged = logged_pacing();
        if logged == expected {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the layer was re-paced {logged:?}, expected {expected:?}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The directory the layer writes this process's log into.
///
/// `log.dir` from this process's own configuration, resolved the way the
/// layer resolves it: the last entry for the key, because that is the one the
/// parser keeps, against the executable's directory, so an absolute path
/// stands as it is. An absent or empty entry means `mtld3d-logs` beside the
/// executable.
fn log_directory() -> std::path::PathBuf {
    let exe = std::env::current_exe().expect("resolve test executable");
    let configured = config_var()
        .and_then(|config| {
            config
                .split(';')
                .filter_map(|segment| segment.split_once('='))
                .filter(|(key, _)| key.trim() == "log.dir")
                .map(|(_, value)| value.trim().to_owned())
                .next_back()
        })
        .filter(|value| !value.is_empty());
    exe.parent()
        .expect("the executable sits in a directory")
        .join(configured.as_deref().unwrap_or("mtld3d-logs"))
}

/// The vsync state of every re-pacing this process has logged, oldest first.
fn logged_pacing() -> Vec<String> {
    logged_lines("re-paced (vsync ")
        .iter()
        .filter_map(|line| line.split_once("re-paced (vsync "))
        .filter_map(|(_, rest)| rest.split(',').next())
        .map(str::to_owned)
        .collect()
}

/// The lines of this process's log that carry `needle`, oldest first.
///
/// The log is the one the layer writes into this process's log directory,
/// which for a workload child holds its device's lines and nobody else's.
pub fn logged_lines(needle: &str) -> Vec<String> {
    process_log()
        .lines()
        .filter(|line| line.contains(needle))
        .map(str::to_owned)
        .collect()
}

/// This process's log as the layer has written it so far; empty before the first line.
fn process_log() -> String {
    let logs = log_directory();
    let Ok(entries) = std::fs::read_dir(&logs) else {
        // The directory appears with the first line the layer writes.
        return String::new();
    };
    let mut files: Vec<_> = entries
        .map(|entry| entry.expect("read a log directory entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "log"))
        .collect();
    assert!(
        files.len() <= 1,
        "one process log beside the child: {files:?}"
    );
    let Some(log) = files.pop() else {
        return String::new();
    };
    std::fs::read_to_string(&log).expect("read the process log")
}

/// Wait until the process log carries `expected` lines with `needle`, and hand them all back.
///
/// The layer's log thread writes a line a moment after the call that
/// produced it returns, so the lines are polled for, within a bound.
pub fn await_logged_lines(needle: &str, expected: usize) -> Vec<String> {
    await_logged_lines_within(needle, expected, Duration::from_secs(10))
}

/// [`await_logged_lines`] with a bound of the caller's.
pub fn await_logged_lines_within(needle: &str, expected: usize, bound: Duration) -> Vec<String> {
    let deadline = std::time::Instant::now() + bound;
    loop {
        let logged = logged_lines(needle);
        if logged.len() >= expected {
            return logged;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{} line(s) with {needle:?} logged, expected {expected}: {logged:?}",
            logged.len()
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// A full-target quad whose texture coordinates address a cube's +X face.
///
/// The whole face carries one colour, so the sampled texel does not depend on
/// where the coordinate lands within it.
const fn cube_face_quad() -> [CubeQuadVertex; 6] {
    [
        cube_quad_vertex(-1.0, 1.0),
        cube_quad_vertex(1.0, 1.0),
        cube_quad_vertex(-1.0, -1.0),
        cube_quad_vertex(1.0, 1.0),
        cube_quad_vertex(1.0, -1.0),
        cube_quad_vertex(-1.0, -1.0),
    ]
}

/// A full-target quad with UVs spanning the unit square and one vertex colour.
fn flat_quad(color: u32) -> [TexturedVertex; 6] {
    let v = |x: f32, y: f32, u: f32, v: f32| TexturedVertex {
        x,
        y,
        z: 0.5,
        color,
        u,
        v,
    };
    [
        v(-1.0, 1.0, 0.0, 0.0),
        v(1.0, 1.0, 1.0, 0.0),
        v(-1.0, -1.0, 0.0, 1.0),
        v(1.0, 1.0, 1.0, 0.0),
        v(1.0, -1.0, 1.0, 1.0),
        v(-1.0, -1.0, 0.0, 1.0),
    ]
}

#[repr(C)]
struct CubeQuadVertex {
    x: f32,
    y: f32,
    z: f32,
    color: u32,
    u: f32,
    v: f32,
    w: f32,
}

const fn cube_quad_vertex(x: f32, y: f32) -> CubeQuadVertex {
    CubeQuadVertex {
        x,
        y,
        z: 0.5,
        color: 0xFFFF_FFFF,
        u: 1.0,
        v: 0.0,
        w: 0.0,
    }
}

/// An upload queued before a same-size `Reset` still reaches the GPU.
///
/// A draw's bind-time flush queues the texture upload onto the pending frame
/// and clears the mip's dirty bit; with no `Present` in between, that op is
/// still queued when `Reset` replaces the frame. Dropping it with the
/// bookkeeping already advanced loses the level's content on the GPU for
/// good: the game believes it uploaded and never rewrites it. HL2's cached
/// VGUI text meshes ride exactly this queue through the same-size Reset its
/// windowed toggle issues, which is issue #76's garbled menu text.
#[test]
fn reset_same_size_keeps_uploads_queued_before_it() {
    const RED: u32 = 0xFFFF_0000;
    const BLACK: u32 = 0xFF00_0000;

    let h = Harness::new();
    let tex = h.create_texture(4, 4, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    {
        let mut level = tex.lock_rect(0, 0);
        level.write_u32(&[RED; 16]);
    }
    // Bind and draw without presenting: the draw schedules the upload onto
    // the pending frame and spends the dirty bit.
    assert_eq!(h.set_texture(0, &tex), 0, "SetTexture before Reset");
    h.select_texture_stage(0);
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "LIGHTING off");
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1),
        0,
        "SetFVF for the pre-Reset draw"
    );
    assert_eq!(h.begin_scene(), 0, "BeginScene before Reset");
    assert_eq!(
        h.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &flat_quad(0xFFFF_FFFF)),
        0,
        "pre-Reset draw"
    );
    assert_eq!(h.end_scene(), 0, "EndScene before Reset");

    assert_eq!(h.reset(640, 480), 0, "same-size Reset must succeed");

    // The dirty bit is spent, so only the pre-Reset upload can have put the
    // texels on the GPU; a Reset that dropped the queued op samples nothing.
    assert_eq!(h.set_texture(0, &tex), 0, "SetTexture after Reset");
    h.select_texture_stage(0);
    assert_eq!(
        h.set_render_state(D3DRS_LIGHTING, 0),
        0,
        "LIGHTING off again"
    );
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1),
        0,
        "SetFVF for the post-Reset draw"
    );
    h.render_once(BLACK, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &flat_quad(0xFFFF_FFFF)),
            0,
            "post-Reset draw"
        );
    });
    assert_pixel_eq(
        h.read_pixel(320, 240),
        RED,
        "the upload queued before the Reset must survive it",
    );
}

/// The state defaults a same-size `Reset` applies reach the encoder.
///
/// `Reset` restores the full-target viewport, and the encoder's viewport is
/// sticky across frames: nothing else re-asserts it, so the ops the
/// state-default restore queues have to land in a frame that is submitted. A
/// pre-`Reset` viewport that survives clips the following frame's `Clear` and
/// draw to the corner it covered.
#[test]
fn reset_same_size_restores_the_rasterized_viewport() {
    const RED: u32 = 0xFFFF_0000;
    const BLUE: u32 = 0xFF00_00FF;
    const BLACK: u32 = 0xFF00_0000;
    const CORNER: u32 = 64;

    let h = Harness::new();
    // Paint the whole target first, so the centre carries a known colour that
    // a viewport-clipped clear and draw would leave untouched.
    h.render_once(BLUE, |_| {});
    assert_pixel_eq(h.read_pixel(320, 240), BLUE, "full-target clear");

    let corner = D3DVIEWPORT9 {
        x: 0,
        y: 0,
        width: CORNER,
        height: CORNER,
        min_z: 0.0,
        max_z: 1.0,
    };
    assert_eq!(h.set_viewport(&corner), 0, "SetViewport before Reset");
    assert_eq!(h.reset(640, 480), 0, "same-size Reset must succeed");

    // No `SetViewport` after the Reset: the default the Reset applies is the
    // only thing that can widen the frame back to the full target.
    h.select_diffuse_stage(0);
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "LIGHTING off");
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1),
        0,
        "SetFVF for the post-Reset draw"
    );
    h.render_once(BLACK, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &flat_quad(RED)),
            0,
            "post-Reset draw"
        );
    });
    assert_pixel_eq(
        h.read_pixel(320, 240),
        RED,
        "the Reset's default viewport must reach the encoder",
    );
}

#[test]
fn reset_clears_the_stage_cube_binding_mask() {
    const RED: u32 = 0xFFFF_0000;
    const GREEN: u32 = 0xFF00_FF00;
    const BLUE: u32 = 0xFF00_00FF;
    const BLACK: u32 = 0xFF00_0000;
    // D3DFVF_TEXCOORDSIZE3(0), the three-component texcoord a cube sample needs.
    const TEXCOORDSIZE3_0: u32 = 0x0001_0000;

    let h = Harness::new();

    // A cube on stage 0, sampled once so the stage's cached cube bit is live
    // going into the Reset. Managed pool, so the texture may outlive the Reset.
    let cube = h.create_cube_texture_owned(4, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    {
        let mut face = cube.lock_rect(0, 0, 0);
        face.write_u32(&[RED; 16]);
    }
    assert_eq!(h.set_cube_texture(0, &cube), 0, "SetTexture(cube)");
    h.select_texture_stage(0);
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1 | TEXCOORDSIZE3_0),
        0,
        "SetFVF for the cube draw"
    );
    h.render_once(BLACK, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &cube_face_quad()),
            0,
            "cube draw"
        );
    });
    assert_pixel_eq(h.read_pixel(320, 240), RED, "cube sample before Reset");

    assert_eq!(h.reset(640, 480), 0, "same-size Reset must succeed");

    // Reset unbinds every stage, and the first draw after it rebuilds the
    // shader variant key from the per-stage kind masks. A cube bit carried
    // over from before the Reset describes a stage that now holds nothing.
    h.select_diffuse_stage(0);
    // Reset restores the D3D9 default `D3DRS_LIGHTING = TRUE`, which the
    // normal-less vertices below would light to black.
    assert_eq!(
        h.set_render_state(D3DRS_LIGHTING, 0),
        0,
        "SetRenderState(LIGHTING)"
    );
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1),
        0,
        "SetFVF for the diffuse draw"
    );
    h.render_once(BLACK, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &flat_quad(BLUE)),
            0,
            "diffuse draw with stage 0 unbound"
        );
    });
    assert_pixel_eq(h.read_pixel(320, 240), BLUE, "diffuse draw after Reset");

    // The stage the cube held samples a 2D texture as a 2D texture.
    let flat = h.create_texture(4, 4, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    {
        let mut level = flat.lock_rect(0, 0);
        level.write_u32(&[GREEN; 16]);
    }
    assert_eq!(h.set_texture(0, &flat), 0, "SetTexture(2D)");
    h.select_texture_stage(0);
    h.render_once(BLACK, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &flat_quad(0xFFFF_FFFF)),
            0,
            "2D draw"
        );
    });
    assert_pixel_eq(h.read_pixel(320, 240), GREEN, "2D sample after Reset");
}

#[test]
fn present_after_resize_reset_without_drawing_reads_black() {
    let h = Harness::new();

    // Fill the current backbuffer with a loud colour and present it, so the
    // device heap holds recycled non-zero memory when the Reset below
    // recreates the backbuffer.
    h.render_once(0xFFFF_00FF, |_| {});

    // A resized Reset destroys the old backbuffer and creates a fresh
    // texture; presenting before any draw or clear publishes it as-is (a
    // scene transition routinely does exactly this). The creation-time
    // clear must make that frame opaque black, not whatever memory the
    // allocation recycled. Note the failure is only guaranteed to
    // reproduce when the heap actually recycles dirty pages, hence the
    // magenta frame above.
    assert_eq!(h.reset(512, 384), 0, "resize Reset must succeed");
    assert_eq!(h.present(), 0, "Present with no draws must succeed");

    for (x, y) in [(0, 0), (511, 0), (0, 383), (511, 383), (256, 192)] {
        assert_pixel_eq(
            h.read_pixel(x, y),
            0xFF00_0000,
            &format!("undrawn post-Reset backbuffer at ({x},{y})"),
        );
    }
}

#[test]
fn reset_resize_grows_backbuffer() {
    let h = Harness::new();
    assert_eq!(h.reset(800, 600), 0, "resize Reset must succeed");
    assert_eq!(h.dims(), (800, 600), "harness tracks new dims");

    let vp = h.viewport();
    assert_eq!((vp.width, vp.height), (800, 600), "viewport follows resize");

    let blue = 0xFF00_00FF;
    h.render_once(blue, |_| {});
    assert_pixel_eq(h.read_pixel(400, 300), blue, "new center renders");
    // (700,500) only exists in the grown 800x600 backbuffer.
    assert_pixel_eq(h.read_pixel(700, 500), blue, "grown backbuffer reachable");
}

/// The name the workload child of the resized-drawable test runs under.
const RESIZED_DRAWABLE_CHILD_NAME: &str = "resized-drawable.exe";

/// A window resized under a presenting device gets a drawable of its new size.
///
/// The presenter re-points the layer's `drawableSize` at its backing store
/// before each `nextDrawable`, on its own thread, so a resize of the window
/// between two presents is the one moment it writes the layer off the main
/// thread. The child presents into occluded windows ([`PRESENT_OCCLUDED`]),
/// so that write and the drawables after it run under the suite's Main
/// Thread Checker, and it reads the resize back from its log: once at the
/// attach, which writes the window's first size, and once more for the new
/// one.
#[test]
fn a_resized_window_presents_through_a_drawable_of_its_new_size() {
    if running_as(RESIZED_DRAWABLE_CHILD_NAME) {
        resized_drawable_workload();
        return;
    }
    run_in_private_log_child_with(
        RESIZED_DRAWABLE_CHILD_NAME,
        DRAWABLE_LOG_FILTER,
        PRESENT_OCCLUDED,
    );
}

/// Present, resize the window and `Reset` to its size, and present until the drawable follows.
fn resized_drawable_workload() {
    const RED: u32 = 0xFFFF_0000;
    const BLUE: u32 = 0xFF00_00FF;
    /// Presents at most after the resize, 20 ms apart, for Wine to resize the views.
    ///
    /// Few enough that one [`DRAWABLE_TIMEOUT`] each still fits the runner's
    /// per-test bound.
    const RESIZE_PRESENTS: usize = 20;

    let h = Harness::new();
    h.render_once(RED, |_| {});
    await_acquired_drawables(h.hwnd(), 1);
    let attached = await_logged_lines("drawable resized", 1);
    mtld3d_tests::resize_window(h.hwnd(), 800, 600);
    assert_eq!(h.reset(800, 600), D3D_OK, "Reset to the window's new size");
    let mut resized = Vec::new();
    let mut presents = 0;
    while presents < RESIZE_PRESENTS {
        h.render_once(BLUE, |_| {});
        presents += 1;
        resized = logged_lines("drawable resized");
        if resized.len() > attached.len() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        resized.len() > attached.len(),
        "the presenter resized the drawable after the window grew: {resized:?}"
    );
    let size = |line: &str| {
        line.rsplit_once("-> ")
            .map(|(_, size)| size.trim().to_owned())
    };
    assert_ne!(
        size(&resized[0]),
        size(&resized[resized.len() - 1]),
        "the drawable moved off the window's first size: {resized:?}"
    );
    // The present before the resize and every one after it reached `nextDrawable`.
    await_acquired_drawables(h.hwnd(), 1 + presents);
    assert_pixel_eq(h.read_pixel(700, 500), BLUE, "the grown back buffer");
}

/// Every `X8R8G8B8` mode `EnumAdapterModes` serves, as `((width, height), hz)`, in its order.
pub fn served_modes_of(h: &Harness) -> Vec<((u32, u32), u32)> {
    (0..h.adapter_mode_count(D3DFMT_X8R8G8B8))
        .map(|index| {
            let mut mode = D3DDISPLAYMODE {
                width: 0,
                height: 0,
                refresh_rate: 0,
                format: 0,
            };
            assert_eq!(
                h.enum_adapter_modes(D3DFMT_X8R8G8B8, index, &mut mode),
                D3D_OK,
                "EnumAdapterModes({index})"
            );
            ((mode.width, mode.height), mode.refresh_rate)
        })
        .collect()
}

/// The same shape as [`fullscreen_params`], windowed.
pub const fn windowed_params(hwnd: usize, width: u32, height: u32) -> D3DPRESENT_PARAMETERS {
    D3DPRESENT_PARAMETERS {
        back_buffer_width: width,
        back_buffer_height: height,
        back_buffer_format: D3DFMT_X8R8G8B8,
        back_buffer_count: 1,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        swap_effect: D3DSWAPEFFECT_DISCARD,
        device_window: hwnd,
        windowed: 1,
        enable_auto_depth_stencil: 0,
        auto_depth_stencil_format: 0,
        flags: 0,
        full_screen_refresh_rate_in_hz: 0,
        presentation_interval: 0,
    }
}

/// The name `a_texture_moving_between_live_devices_leaves_the_first` runs its workload under.
const TEXTURE_MOVE_CHILD_NAME: &str = "texture-move.exe";

/// The child's log filter: the texture's move and the encoders' cache records.
const TEXTURE_MOVE_LOG_FILTER: &str =
    "warn,mtld3d::d3d9::tex=info,mtld3d::unix=debug,mtld3d::unix::command=warn";

/// A texture taken over by a second live device leaves the first device's encoder.
///
/// A `D3DPOOL_MANAGED` texture follows the device it is drawn with. The
/// device it leaves had created Metal storage for it, and the destroy a
/// texture's release sends goes to the device it is attached to at that
/// point, which is the new one: without a destroy of its own, the first
/// device kept that storage until it was released. The workload runs in a
/// process of its own, so the log it reads holds its devices' lines alone.
#[test]
fn a_texture_moving_between_live_devices_leaves_the_first() {
    if running_as(TEXTURE_MOVE_CHILD_NAME) {
        texture_move_workload();
        return;
    }
    run_in_private_log_child(TEXTURE_MOVE_CHILD_NAME, TEXTURE_MOVE_LOG_FILTER);
}

/// Draw with a managed texture on one device, then on a second, and wait for the first to drop it.
fn texture_move_workload() {
    const GREEN: u32 = 0xFF00_FF00;
    let triangle = [
        PosVertex {
            x: 0.0,
            y: 0.5,
            z: 0.5,
        },
        PosVertex {
            x: 0.5,
            y: -0.5,
            z: 0.5,
        },
        PosVertex {
            x: -0.5,
            y: -0.5,
            z: 0.5,
        },
    ];
    let draw_with = |h: &Harness, texture: &Texture<'_>| {
        assert_eq!(h.set_texture(0, texture), D3D_OK, "SetTexture");
        assert_eq!(h.set_fvf(D3DFVF_XYZ), D3D_OK, "SetFVF");
        h.render_once(GREEN, |d| {
            assert_eq!(
                d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &triangle),
                D3D_OK,
                "draw"
            );
        });
        // The read-back waits for the encoder to have replayed the frame.
        let _ = h.read_pixel(1, 1);
        assert_eq!(h.clear_texture(0), D3D_OK, "unbind the texture");
    };

    let first = Harness::new();
    let second = Harness::new();
    let texture = first.create_texture(2, 2, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    texture.lock_rect(0, 0).write_u32(&[GREEN; 4]);
    draw_with(&first, &texture);
    draw_with(&second, &texture);

    let moved = await_logged_lines("rehydrated for new device", 1);
    let id = moved[0]
        .split_once(" tex ")
        .and_then(|(_, rest)| rest.split_whitespace().next())
        .expect("the move line names the texture")
        .to_owned();
    // The first device's next frame carries the destroy its encoder runs.
    assert_eq!(
        first.present(),
        D3D_OK,
        "a present on the device the texture left"
    );
    let _ = first.read_pixel(1, 1);
    await_logged_lines(&format!("texture {id} left the encoder cache"), 1);
    drop(texture);
}

#[test]
fn reset_balances_device_refcount() {
    // Reset must not leak a device reference. A leak would mean the device's
    // refcount never returns to zero after a resolution change, so it could
    // never be destroyed (WoW resets on resolution change).
    let h = Harness::new();
    let base = h.device_refcount();
    assert_eq!(h.reset(640, 480), 0, "same-size Reset");
    assert_eq!(
        h.device_refcount(),
        base,
        "same-size Reset must not leak a device reference",
    );
    assert_eq!(h.reset(800, 600), 0, "resize Reset");
    assert_eq!(
        h.device_refcount(),
        base,
        "resize Reset must not leak a device reference",
    );
}

#[test]
fn the_display_mode_names_its_holder_until_it_is_given_back() {
    // What a test that waited too long for the mode reports: the test that
    // holds it now, and never one that has given it back.
    let name = current_test_path();
    let h = Harness::factory_only();
    h.hold_display_mode();
    let held = display_mode_holder();
    let seconds = held
        .strip_prefix(&format!("held by {name} for "))
        .and_then(|rest| rest.strip_suffix(" s"));
    assert!(
        seconds.is_some_and(|seconds| seconds.parse::<u64>().is_ok()),
        "while this test holds the mode: {held}"
    );
    drop(h);
    let after = display_mode_holder();
    assert!(!after.contains(&name), "after it gave it back: {after}");
}

#[test]
fn set_cursor_properties_rejects_oversize() {
    // A cursor bitmap larger than the adapter display mode is rejected with
    // D3DERR_INVALIDCALL, while an in-bounds bitmap is accepted. The bound
    // check sizes the cursor relative to GetAdapterDisplayMode (the desktop
    // resolution, not the backbuffer).
    let h = Harness::new();
    // The display mode read below has to stay the mode the oversize cursor
    // is checked against.
    h.hold_display_mode();

    let mut mode = D3DDISPLAYMODE {
        width: 0,
        height: 0,
        refresh_rate: 0,
        format: 0,
    };
    assert_eq!(
        h.adapter_display_mode(&mut mode),
        D3D_OK,
        "GetAdapterDisplayMode",
    );

    // Largest power-of-two width within the display mode; doubling it exceeds
    // the mode regardless of the host resolution.
    let mut fit_w = 1u32;
    while fit_w * 2 <= mode.width {
        fit_w *= 2;
    }

    let small = h.create_offscreen_plain_surface(32, 32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
    assert_eq!(
        h.set_cursor_properties_hr(0, 0, &small),
        D3D_OK,
        "in-bounds 32x32 cursor must be accepted",
    );

    let oversize =
        h.create_offscreen_plain_surface(fit_w * 2, 32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
    assert_eq!(
        h.set_cursor_properties_hr(0, 0, &oversize),
        D3DERR_INVALIDCALL,
        "cursor wider than the display mode must be rejected",
    );
}

#[test]
fn each_direct3d9_resolves_its_own_configuration() {
    // Configuration belongs to the interface: a second `Direct3DCreate9` in
    // the same process resolves `MTLD3D_CONFIG` afresh and neither interface
    // sees the other's answers. `caps.dfFormats` is observable on the factory
    // alone through `CheckDeviceFormat`, so no device is needed.
    let hidden = Harness::factory_only_with_config("caps.dfFormats=false");
    let probe = |h: &Harness| {
        h.check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_DEPTHSTENCIL,
            D3DRTYPE_SURFACE,
            D3DFMT_DF24,
        )
    };
    assert_eq!(
        probe(&hidden),
        D3DERR_NOTAVAILABLE,
        "the first interface hides DF24"
    );

    let advertised = Harness::factory_only_with_config("caps.dfFormats=true");
    assert_eq!(
        probe(&advertised),
        D3D_OK,
        "the second interface resolved its own configuration"
    );
    assert_eq!(
        probe(&hidden),
        D3DERR_NOTAVAILABLE,
        "the first interface kept its configuration"
    );
}

#[test]
fn an_option_variable_sets_its_option_below_the_config_variable() {
    // `MTLD3D_CONFIG_<KEY>` sets one option of the interface created while it
    // is set, `MTLD3D_CONFIG` wins over it, and one that names no option
    // changes nothing.
    let probe = |variables: &[(&str, &str)], entries: &str| {
        Harness::factory_only_with_variables(variables, entries).check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_DEPTHSTENCIL,
            D3DRTYPE_SURFACE,
            D3DFMT_DF24,
        )
    };
    let hide = [("MTLD3D_CONFIG_CAPS_DFFORMATS", "false")];
    assert_eq!(
        probe(&hide, ""),
        D3DERR_NOTAVAILABLE,
        "the variable hides DF24"
    );
    assert_eq!(
        probe(&hide, "caps.dfFormats=true"),
        D3D_OK,
        "MTLD3D_CONFIG beats the variable"
    );
    assert_eq!(
        probe(&[("MTLD3D_CONFIG_CAPS_DFFORMAT", "false")], ""),
        D3D_OK,
        "a variable that names no option is ignored"
    );
}

#[test]
fn hidden_df_formats_answer_no_to_every_multisample_count() {
    // `caps.dfFormats = false` hides DF16 and DF24 from the format and
    // depth-stencil-match answers, and the multisample answer hides them at
    // every count above one too, while the interface that advertises them
    // multisamples them where the device multisamples at all.
    let hidden = Harness::factory_only_with_config("caps.dfFormats=false");
    let advertised = Harness::factory_only_with_config("caps.dfFormats=true");
    let device_multisamples = |samples| {
        advertised
            .check_device_multi_sample_type(D3DFMT_X8R8G8B8, 1, samples)
            .0
            == D3D_OK
    };
    for format in [D3DFMT_DF16, D3DFMT_DF24] {
        assert_eq!(
            hidden.check_depth_stencil_match(D3DFMT_X8R8G8B8, D3DFMT_X8R8G8B8, format),
            D3DERR_NOTAVAILABLE,
            "hidden {format:#x} depth-stencil match"
        );
        for samples in [
            D3DMULTISAMPLE_2_SAMPLES,
            D3DMULTISAMPLE_4_SAMPLES,
            D3DMULTISAMPLE_8_SAMPLES,
        ] {
            assert_eq!(
                hidden.check_device_multi_sample_type(format, 1, samples).0,
                D3DERR_NOTAVAILABLE,
                "hidden {format:#x} at {samples} samples"
            );
            if device_multisamples(samples) {
                assert_eq!(
                    advertised
                        .check_device_multi_sample_type(format, 1, samples)
                        .0,
                    D3D_OK,
                    "advertised {format:#x} at {samples} samples"
                );
            }
        }
    }
}

#[test]
fn a_device_keeps_the_configuration_of_the_interface_that_created_it() {
    // The device takes its configuration from the interface that created it.
    // `memory.vramBudgetMB` caps what `GetAvailableTextureMem` reports, so a
    // device from each of two interfaces reports each interface's own cap.
    // The devices are sequential: the second is created after the first is
    // released.
    const MIB: u32 = 1024 * 1024;
    let first = Harness::with_config("memory.vramBudgetMB=64");
    assert!(
        first.available_texture_mem() <= 64 * MIB,
        "the first device reports at most its interface's 64 MiB budget"
    );
    assert_eq!(first.release_device(), 0, "the first device is released");

    let second = Harness::with_config("memory.vramBudgetMB=256");
    let reported = second.available_texture_mem();
    assert!(
        reported > 64 * MIB && reported <= 256 * MIB,
        "the second device reports its own interface's 256 MiB budget, got {reported}"
    );
}

#[test]
fn a_second_device_renders_after_the_first_is_destroyed() {
    // The unix side keeps an attachment record per device, holding the metal
    // view, its layer and its window from CreateDevice on, and reconciles it
    // against the display from the main thread. Releasing a device retires
    // its record before the view is released, and the next device's own
    // attach registers a record of its own. Both devices present past the
    // interval at which the presenting thread asks the main thread for a
    // reconciliation, so that walk runs on the first device's record while it
    // is live and on the second device's once it has replaced it.
    const PRESENTS: u32 = 40;
    const RED: u32 = 0xFFFF_0000;
    const GREEN: u32 = 0xFF00_FF00;

    let first = Harness::new();
    for _ in 0..PRESENTS {
        first.render_once(RED, |_| {});
    }
    assert_pixel_eq(first.read_pixel(1, 1), RED, "first device");
    // The window outlives the device it served.
    assert_eq!(
        first.release_device(),
        0,
        "the first device is fully released"
    );

    let second = Harness::new();
    for _ in 0..PRESENTS {
        second.render_once(GREEN, |_| {});
    }
    assert_pixel_eq(
        second.read_pixel(1, 1),
        GREEN,
        "second device after the first was released",
    );
}

/// The name the workload child of the device-recreation pipeline test runs under.
const PIPELINE_CYCLES_CHILD_NAME: &str = "pipeline-cycles.exe";

#[test]
fn device_recreation_releases_every_pipeline_it_built() {
    if running_as(PIPELINE_CYCLES_CHILD_NAME) {
        pipeline_cycles_workload();
        return;
    }
    // Every pipeline create and release is read out of the process log, and
    // in the suite's process other tests' devices build and release their
    // own. The workload runs in a process of its own, with the unix side's
    // debug records on: those are the lines that carry the handles.
    run_in_private_log_child(PIPELINE_CYCLES_CHILD_NAME, "warn,mtld3d::unix=debug");
}

/// Recreate a device four times, as a game does on each mode switch, matching creates to releases.
///
/// Each cycle is one device on a window of its own, on a thread of its own,
/// drawing the same quad with colour writes on and then off, so the draw's
/// pipeline and its no-colour sibling are both built. The shader cache is on
/// and starts empty beside the private executable, so the first device
/// compiles live and every later one prewarms what the first recorded.
///
/// Once a device is gone, every pipeline handle created so far has been
/// released as many times as it was created, so no device's pipelines
/// outlive it. The recreated devices each build the same number, so a
/// recreate rebuilds one set instead of adding to one it kept.
fn pipeline_cycles_workload() {
    const CYCLES: usize = 4;
    const RED: u32 = 0xFFFF_0000;
    const BLUE: u32 = 0xFF00_00FF;

    let mut built = Vec::with_capacity(CYCLES);
    for cycle in 1..=CYCLES {
        let before = created_pipelines(&process_log()).len();
        std::thread::scope(|scope| {
            spawn_scoped(scope, || {
                let h = Harness::with_config("shaderCache.enable=true");
                assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "LIGHTING off");
                assert_eq!(
                    h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1),
                    0,
                    "SetFVF"
                );
                h.render_once(BLUE, |d| {
                    assert_eq!(
                        d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &flat_quad(RED)),
                        0,
                        "colour draw"
                    );
                });
                assert_pixel_eq(h.read_pixel(320, 240), RED, "the colour draw lands");
                assert_eq!(
                    h.set_render_state(D3DRS_COLORWRITEENABLE, 0),
                    0,
                    "colour writes off"
                );
                h.render_once(BLUE, |d| {
                    assert_eq!(
                        d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &flat_quad(RED)),
                        0,
                        "no-colour draw"
                    );
                });
                assert_pixel_eq(
                    h.read_pixel(320, 240),
                    BLUE,
                    "the no-colour draw keeps the clear",
                );
            });
        });
        let created = await_pipelines_released(cycle);
        built.push(created - before);
    }
    assert!(
        built[0] >= 2,
        "the first device built both pipelines: {built:?}"
    );
    assert!(
        built[1..].iter().all(|&count| count == built[1]),
        "every recreated device builds the same set: {built:?}"
    );
}

/// Wait until every render pipeline created so far is released; return how many were created.
///
/// The release is logged by the device's teardown, which has returned by
/// the time this is called; the layer's log thread writes the lines a moment
/// later, so they are polled for, within a bound. Handles are compared as a
/// multiset: an address a released pipeline had can be handed to a later one.
fn await_pipelines_released(cycle: usize) -> usize {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let log = process_log();
        let mut created = created_pipelines(&log);
        let mut released = released_pipelines(&log);
        created.sort_unstable();
        released.sort_unstable();
        if !created.is_empty() && created == released {
            return created.len();
        }
        assert!(
            std::time::Instant::now() < deadline,
            "after device {cycle}, {} pipeline(s) created and {} released; \
             created {created:#x?}, released {released:#x?}",
            created.len(),
            released.len()
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The render pipeline handles the unix side logged as created, oldest first.
fn created_pipelines(log: &str) -> Vec<u64> {
    log.lines()
        .filter_map(|line| line.split_once("created render pipeline 0x"))
        .map(|(_, rest)| {
            let digits = rest.split(' ').next().unwrap_or_default();
            u64::from_str_radix(digits, 16).expect("a created pipeline names its handle in hex")
        })
        .collect()
}

/// The render pipeline handles the unix side logged as released by a bulk destroy.
///
/// The destroy line prints its handles as a pretty-printed hex list, one
/// handle per line after the header, closed by `]`.
fn released_pipelines(log: &str) -> Vec<u64> {
    let mut released = Vec::new();
    let mut in_list = false;
    for line in log.lines() {
        if line.contains("DestroyResourcesBulk RenderPipeline x") {
            in_list = true;
            continue;
        }
        if !in_list {
            continue;
        }
        let entry = line.trim().trim_end_matches(',');
        if let Some(digits) = entry.strip_prefix("0x") {
            released.push(
                u64::from_str_radix(digits, 16).expect("a released pipeline is logged in hex"),
            );
        } else {
            in_list = false;
        }
    }
    released
}

#[test]
fn a_harness_with_its_own_configuration_leaves_the_environment_alone() {
    // The entries a harness carries are resolved by its own `Direct3DCreate9`
    // and never stay in `MTLD3D_CONFIG`, where every later interface in the
    // process would read them. Both reads go through the shared lock, so a
    // window another test holds open on its own thread cannot be mistaken
    // for a leak.
    let before = config_var();
    let own = Harness::factory_only_with_config("caps.dfFormats=false");
    assert_eq!(
        config_var(),
        before,
        "the variable is back before the constructor returns"
    );
    let plain = Harness::factory_only();
    let probe = |h: &Harness| {
        h.check_device_format(
            D3DFMT_X8R8G8B8,
            D3DUSAGE_DEPTHSTENCIL,
            D3DRTYPE_SURFACE,
            D3DFMT_DF24,
        )
    };
    assert_eq!(
        probe(&own),
        D3DERR_NOTAVAILABLE,
        "the entry reached its own interface"
    );
    assert_eq!(probe(&plain), D3D_OK, "and no interface created after it");
}
