//! Pins what `ProgramReads` records per program and what each narrowing step drops.
//!
//! Each narrowing test takes two draw states that differ in one field the
//! program cannot read and checks that they narrow to one key, which emits
//! the MSL the draw state emits, while a program that reads the field keeps
//! it and emits different MSL for each value.

use super::{
    super::{
        DxsoProgram, VsSamplerKinds, emit_ps_programmable, emit_vs_programmable_named, parse,
        tests::{key_diff, pixel_program},
    },
    ProgramReads, VariantFlags, VariantKey,
};

const PS_1_1_TEX: &str = "ps_1_1 tex t0; mul r0, t0, v0";
const PS_1_1_TEXBEM: &str = "ps_1_1 tex t0; texbem t1, t0; mov r0, t1";
const PS_1_4: &str = "ps_1_4 texld r0, t0; mul r0, r0, v0";
const PS_2_0_2D: &str = "ps_2_0 dcl_2d s0; texld r0, t0, s0";
const PS_2_0_CUBE_VOLUME: &str = "ps_2_0 dcl_cube s1; dcl_volume s2; texld both";
const PS_2_0_COLOR: &str = "ps_2_0 dcl v0; mov oC0, v0";
const PS_2_0_MRT: &str = "ps_2_0 mov oC0..oC2, c0";
const PS_3_0_DEPTH: &str = "ps_3_0 texld r0, v0, s0; mov oDepth, r0.x";
const PS_3_0_COLOR: &str = "ps_3_0 dcl_color0 v0; mov oC0, v0";
const PS_3_0_TEXCOORD: &str = "ps_3_0 dcl_texcoord0 v0; mov oC0, v0";
const PS_3_0_CONSTANT: &str = "ps_3_0 mov oC0, c0";

fn emit(ps: &DxsoProgram, key: VariantKey) -> String {
    emit_ps_programmable(ps, key).expect("emit the test program")
}

/// `a` and `b` narrow to one key under `ps`, whose MSL is what each of them emits.
fn assert_unread(name: &str, a: VariantKey, b: VariantKey) {
    let ps = pixel_program(name);
    let reads = ProgramReads::of(&ps);
    let narrowed = reads.narrow_ps_variant(a);
    assert_eq!(
        narrowed,
        reads.narrow_ps_variant(b),
        "{name}: {} must narrow to one key",
        key_diff(&a, &b)
    );
    for state in [a, b] {
        assert_eq!(
            emit(&ps, state),
            emit(&ps, narrowed),
            "{name}: the narrowed key emits the draw's MSL"
        );
    }
}

/// `ps` keeps `a` and `b` apart, and they emit different MSL.
fn assert_read(name: &str, a: VariantKey, b: VariantKey) {
    let ps = pixel_program(name);
    let reads = ProgramReads::of(&ps);
    let (a, b) = (reads.narrow_ps_variant(a), reads.narrow_ps_variant(b));
    assert_ne!(a, b, "{name}: {} must survive narrowing", key_diff(&a, &b));
    assert_ne!(
        emit(&ps, a),
        emit(&ps, b),
        "{name}: the field changes the MSL"
    );
}

#[test]
fn each_program_records_what_it_reads() {
    let cases: [(&str, u16, u8, u8, VariantFlags); 11] = [
        (
            PS_1_1_TEX,
            0b1,
            0b1,
            0x11,
            VariantFlags::NO_DEPTH_ATTACHMENT,
        ),
        (
            PS_1_1_TEXBEM,
            0b11,
            0b11,
            0x11,
            VariantFlags::NO_DEPTH_ATTACHMENT | VariantFlags::FLAT_SHADE,
        ),
        (PS_1_4, 0b1, 0, 0x11, VariantFlags::NO_DEPTH_ATTACHMENT),
        (
            PS_2_0_2D,
            0b1,
            0,
            0x11,
            VariantFlags::NO_DEPTH_ATTACHMENT | VariantFlags::FLAT_SHADE,
        ),
        (
            PS_2_0_CUBE_VOLUME,
            0b110,
            0,
            0x11,
            VariantFlags::NO_DEPTH_ATTACHMENT | VariantFlags::FLAT_SHADE,
        ),
        (PS_2_0_COLOR, 0, 0, 0x11, VariantFlags::NO_DEPTH_ATTACHMENT),
        (
            PS_2_0_MRT,
            0,
            0,
            0x77,
            VariantFlags::NO_DEPTH_ATTACHMENT | VariantFlags::FLAT_SHADE,
        ),
        (PS_3_0_DEPTH, 0b1, 0, 0x11, VariantFlags::FLAT_SHADE),
        (PS_3_0_COLOR, 0, 0, 0x11, VariantFlags::NO_DEPTH_ATTACHMENT),
        (
            PS_3_0_TEXCOORD,
            0,
            0,
            0x11,
            VariantFlags::NO_DEPTH_ATTACHMENT | VariantFlags::FLAT_SHADE,
        ),
        (
            PS_3_0_CONSTANT,
            0,
            0,
            0x11,
            VariantFlags::NO_DEPTH_ATTACHMENT | VariantFlags::FLAT_SHADE,
        ),
    ];
    for (name, samplers, projected, color_keep, unread) in cases {
        let reads = ProgramReads::of(&pixel_program(name));
        assert_eq!(reads.sampler_mask(), samplers, "{name}: declared samplers");
        assert_eq!(reads.projected_mask, projected, "{name}: projected stages");
        assert_eq!(reads.color_out_keep, color_keep, "{name}: colour bits");
        assert_eq!(reads.unread_flags, unread, "{name}: unread flags");
    }
}

#[test]
fn an_sm1_depth_op_writes_depth_and_an_undeclared_sm3_input_reads_a_colour() {
    // ps_1_4 { texdepth r5 }: the op writes the fragment depth itself.
    let texdepth = parse(&[0xFFFF_0104, 0x0000_0057, 0x800F_0005, 0x0000_FFFF]).expect("ps_1_4");
    assert!(texdepth.writes_depth());
    // ps_3_0 { mov oC0, v1 }: an input no `dcl` names reads colour 1.
    let undeclared = parse(&[
        0xFFFF_0300,
        0x0200_0001,
        0x800F_0800,
        0x90E4_0001,
        0x0000_FFFF,
    ])
    .expect("ps_3_0");
    assert!(undeclared.reads_color_input());
}

#[test]
fn a_vertex_shader_records_its_vertex_fetch_slots_and_no_pixel_facts() {
    let vs = vertex_fetch_shader();
    let reads = ProgramReads::of(&vs);
    assert_eq!(reads.sampler_mask(), 0b1);
    assert_eq!(reads.explicit_lod_mask(), 0b1);
    assert_eq!(reads.projected_mask, 0);
    assert!(
        reads
            .unread_flags
            .contains(VariantFlags::NO_DEPTH_ATTACHMENT | VariantFlags::FLAT_SHADE)
    );
}

#[test]
fn a_sampler_mask_bit_on_an_undeclared_slot_is_dropped() {
    let volume = |slot: u16| VariantKey {
        volume_sampler_mask: 1 << slot,
        ..VariantKey::DEFAULT
    };
    assert_unread(PS_2_0_2D, VariantKey::DEFAULT, volume(5));
    assert_read(PS_2_0_CUBE_VOLUME, VariantKey::DEFAULT, volume(1));
    let other_slots = VariantKey {
        depth_sampler_mask: 1 << 3,
        fetch4_mask: 1 << 4,
        cube_sampler_mask: 1 << 7,
        ..VariantKey::DEFAULT
    };
    assert_unread(PS_1_1_TEX, VariantKey::DEFAULT, other_slots);
}

#[test]
fn a_colour_output_the_program_does_not_write_is_dropped() {
    let present = |color_out_mask: u8| VariantKey {
        color_out_mask,
        ..VariantKey::DEFAULT
    };
    assert_unread(PS_2_0_2D, present(0), present(0b1110));
    assert_unread(PS_2_0_MRT, present(0b0110), present(0b1110));
    assert_read(PS_2_0_MRT, present(0), present(0b0010));
    // The linear flag of an output the program cannot export.
    let srgb = |color_out_mask: u8| VariantKey {
        color_out_mask,
        flags: VariantFlags::SRGB_WRITE,
        ..VariantKey::DEFAULT
    };
    assert_unread(PS_2_0_2D, srgb(0b0010), srgb(0b0010 | 0b0010_0000));
    assert_read(PS_2_0_MRT, srgb(0b0010), srgb(0b0010 | 0b0010_0000));
}

#[test]
fn no_depth_attachment_is_dropped_for_a_program_that_writes_no_depth() {
    let no_depth = VariantKey {
        flags: VariantFlags::NO_DEPTH_ATTACHMENT,
        ..VariantKey::DEFAULT
    };
    assert_unread(PS_2_0_2D, VariantKey::DEFAULT, no_depth);
    assert_unread(PS_1_1_TEX, VariantKey::DEFAULT, no_depth);
    assert_read(PS_3_0_DEPTH, VariantKey::DEFAULT, no_depth);
}

#[test]
fn a_projected_stage_the_program_does_not_project_is_dropped() {
    let projected = |tt_projected_mask: u8, cube_sampler_mask: u16| VariantKey {
        cube_sampler_mask,
        tt_projected_mask,
        ..VariantKey::DEFAULT
    };
    // SM2 and `ps_1_4` ignore the flag; SM1 `tex` reads it for its own stage only.
    assert_unread(PS_2_0_2D, projected(0, 0), projected(0b1, 0));
    assert_unread(PS_1_4, projected(0, 0), projected(0b1, 0));
    assert_unread(PS_1_1_TEX, projected(0, 0), projected(0b10, 0));
    assert_read(PS_1_1_TEX, projected(0, 0), projected(0b1, 0));
    assert_read(PS_1_1_TEXBEM, projected(0b1, 0), projected(0b11, 0));
    // A cube takes no divide.
    assert_unread(PS_1_1_TEX, projected(0, 0b1), projected(0b1, 0b1));
}

#[test]
fn the_vertex_fog_formula_never_reaches_the_pixel_shader() {
    let fog = |fog_mode: u8| VariantKey {
        fog_mode,
        ..VariantKey::DEFAULT
    };
    let ps = pixel_program(PS_2_0_2D);
    assert_eq!(
        emit(&ps, fog(1)),
        emit(&ps, fog(3)),
        "any vertex fog mode blends the same factor"
    );
    assert_read(PS_2_0_2D, fog(0), fog(1));
}

#[test]
fn an_alpha_test_that_passes_everything_emits_no_test() {
    let alpha = |alpha_func: u8| VariantKey {
        alpha_func,
        ..VariantKey::DEFAULT
    };
    let ps = pixel_program(PS_2_0_2D);
    assert_eq!(emit(&ps, alpha(0)), emit(&ps, alpha(8)), "D3DCMP_ALWAYS");
    assert!(
        emit(&ps, alpha(9)).contains("if (!(true)) discard_fragment();"),
        "a value outside D3DCMPFUNC discards nothing"
    );
    assert_read(PS_2_0_2D, alpha(0), alpha(5));
}

#[test]
fn flat_shading_is_dropped_for_a_program_that_reads_no_colour() {
    let flat = VariantKey {
        flags: VariantFlags::FLAT_SHADE,
        ..VariantKey::DEFAULT
    };
    for name in [PS_3_0_TEXCOORD, PS_3_0_CONSTANT, PS_2_0_2D, PS_1_1_TEXBEM] {
        let ps = pixel_program(name);
        let reads = ProgramReads::of(&ps);
        assert_eq!(
            reads.narrow_ps_variant(flat),
            VariantKey::DEFAULT,
            "{name}: one key with and without flat shading"
        );
        let body = emit(&ps, VariantKey::DEFAULT);
        assert!(
            !body.contains("in.color"),
            "{name} reads no colour:\n{body}"
        );
        assert_eq!(
            emit(&ps, flat).replace(" [[flat]]", ""),
            body,
            "{name}: flat shading only qualifies the unread colour inputs"
        );
    }
    for name in [PS_3_0_COLOR, PS_2_0_COLOR, PS_1_1_TEX, PS_1_4] {
        assert_read(name, VariantKey::DEFAULT, flat);
    }
}

#[test]
fn a_fetch4_slot_drops_its_raw_depth_bits() {
    let gather = VariantKey {
        fetch4_mask: 1,
        depth_sampler_mask: 1,
        ..VariantKey::DEFAULT
    };
    let raw = VariantKey {
        depth_fetch_mask: 1,
        raw_depth_red_mask: 1,
        ..gather
    };
    assert_unread(PS_2_0_2D, gather, raw);
    let compare = VariantKey {
        fetch4_mask: 0,
        ..gather
    };
    assert_read(
        PS_2_0_2D,
        compare,
        VariantKey {
            depth_fetch_mask: 1,
            ..compare
        },
    );
}

/// `vs_3_0 { dcl_2d s0; dcl_position v0; texldl r0, c0, s0; mov oPos, r0; }`.
fn vertex_fetch_shader() -> DxsoProgram {
    parse(&[
        0xFFFE_0300,
        0x0200_001F,
        0x9000_0000,
        0xA00F_0800,
        0x0200_001F,
        0x8000_0000,
        0x900F_0000,
        0x0300_005F,
        0x800F_0000,
        0xA0E4_0000,
        0xA0E4_0800,
        0x0200_0001,
        0xC00F_0000,
        0x80E4_0000,
        0x0000_FFFF,
    ])
    .expect("vs_3_0")
}

#[test]
fn a_vertex_slot_the_shader_does_not_declare_keeps_no_texture_kind() {
    let vs = vertex_fetch_shader();
    let reads = ProgramReads::of(&vs);
    let emit = |kinds: VsSamplerKinds| {
        emit_vs_programmable_named(&vs, "vs", u16::MAX, 0, kinds).expect("emit vs_3_0")
    };
    let other_slots = VsSamplerKinds {
        volume_mask: 0b0100,
        cube_mask: 0b1010,
        lod_table: true,
    };
    let narrowed = reads.narrow_vs_kinds(other_slots);
    assert_eq!(
        narrowed,
        VsSamplerKinds {
            lod_table: true,
            ..VsSamplerKinds::default()
        }
    );
    assert_eq!(emit(narrowed), emit(other_slots));
    let own_slot = VsSamplerKinds {
        cube_mask: 0b0001,
        ..VsSamplerKinds::default()
    };
    assert_eq!(reads.narrow_vs_kinds(own_slot), own_slot);
    assert_ne!(emit(own_slot), emit(VsSamplerKinds::default()));
}
