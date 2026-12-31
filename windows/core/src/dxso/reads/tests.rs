//! Pins what `ProgramReads` records per program and what each narrowing step drops.
//!
//! Each narrowing test takes two draw states that differ in one field the
//! program cannot read and checks that they narrow to one key, which emits
//! the MSL the draw state emits, while a program that reads the field keeps
//! it and emits different MSL for each value. A sweep then moves every field
//! and flag over a set of hand-assembled programs.

use std::collections::{BTreeMap, btree_map::Entry};

use super::{
    super::{
        DxsoProgram, VsSamplerKinds, emit_ps_programmable, emit_vs_programmable_with,
        link::PsInputs, parse,
    },
    ProgramReads, VariantFlags, VariantKey, keyed_alpha_func,
};

const PS_1_1: u32 = 0xFFFF_0101;
const PS_1_3: u32 = 0xFFFF_0103;
const PS_1_4: u32 = 0xFFFF_0104;
const PS_2_0: u32 = 0xFFFF_0200;
const PS_3_0: u32 = 0xFFFF_0300;
const END: u32 = 0x0000_FFFF;

const TEMP: u32 = 0;
const INPUT: u32 = 1;
const CONST: u32 = 2;
/// `tN` in a pixel shader.
const TEXTURE: u32 = 3;
const COLOR_OUT: u32 = 8;
const DEPTH_OUT: u32 = 9;
const SAMPLER: u32 = 10;
/// `vPos` is register 0 of this file.
const MISC: u32 = 17;
const LABEL: u32 = 18;

const OP_MOV: u32 = 1;
const OP_ADD: u32 = 2;
const OP_MUL: u32 = 5;
const OP_CALL: u32 = 25;
const OP_RET: u32 = 28;
const OP_LABEL: u32 = 30;
const OP_DCL: u32 = 31;
/// `texld`, and `tex` in `ps_1_0` to `ps_1_3`.
const OP_TEX: u32 = 66;
const OP_TEXBEM: u32 = 67;
const OP_TEXM3X2PAD: u32 = 71;
const OP_DEF: u32 = 81;
const OP_TEXM3X2DEPTH: u32 = 84;
const OP_TEXDEPTH: u32 = 87;
/// The `ps_1_4` marker between the two texture-addressing passes.
const OP_PHASE: u32 = 0xFFFD;

/// The `dcl` usage token of a sampler: `D3DSTT_2D`, `D3DSTT_CUBE`, `D3DSTT_VOLUME`.
const DCL_2D: u32 = 0x9000_0000;
const DCL_CUBE: u32 = 0x9800_0000;
const DCL_VOLUME: u32 = 0xA000_0000;
/// The `dcl` usage token of a `ps_2_0` input or of `vPos`, which carry no semantic.
const DCL_PLAIN: u32 = 0x8000_0000;

const USAGE_NORMAL: u32 = 3;
const USAGE_TEXCOORD: u32 = 5;
const USAGE_COLOR: u32 = 10;

/// An instruction token naming `opcode` and the operand token count after it.
const fn op(opcode: u32, operands: u32) -> u32 {
    opcode | (operands << 24)
}

/// A parameter token naming register `index` of the register file `file`.
const fn reg(file: u32, index: u32) -> u32 {
    0x8000_0000 | ((file & 0x7) << 28) | (((file >> 3) & 0x3) << 11) | index
}

/// A destination parameter writing the lanes in `mask`.
const fn dst(file: u32, index: u32, mask: u32) -> u32 {
    reg(file, index) | (mask << 16)
}

/// A source parameter read with the identity swizzle.
const fn src(file: u32, index: u32) -> u32 {
    reg(file, index) | (0xE4 << 16)
}

/// The `dcl` usage token of an `SM3` semantic.
const fn usage(usage: u32, index: u32) -> u32 {
    0x8000_0000 | usage | (index << 16)
}

/// `def c0, 1, 0, 0, 1`.
fn def_c0() -> [u32; 6] {
    [
        op(OP_DEF, 5),
        dst(CONST, 0, 0xF),
        1.0f32.to_bits(),
        0,
        0,
        1.0f32.to_bits(),
    ]
}

const PS_1_1_TEX: &str = "ps_1_1 tex t0; mul r0, t0, v0";
const PS_1_1_TEXBEM: &str = "ps_1_1 tex t0; texbem t1, t0; mov r0, t1";
const PS_1_4_TEXDEPTH: &str = "ps_1_4 texld r0, t0; phase; texdepth r5";
const PS_1_3_TEXM3X2DEPTH: &str = "ps_1_3 tex t0; texm3x2pad t1, t0; texm3x2depth t2, t0";
const PS_1_4_TEXLD: &str = "ps_1_4 texld r0, t0; mul r0, r0, v0";
const PS_2_0_2D: &str = "ps_2_0 dcl_2d s0; texld r0, t0, s0";
const PS_2_0_CUBE_VOLUME: &str = "ps_2_0 dcl_cube s1; dcl_volume s2; texld both";
const PS_2_0_COLOR: &str = "ps_2_0 dcl v0; mov oC0, v0";
const PS_2_0_MRT: &str = "ps_2_0 mov oC0..oC2, c0";
const PS_3_0_DEPTH: &str = "ps_3_0 texld r0, v0, s0; mov oDepth, r0.x";
const PS_3_0_COLOR: &str = "ps_3_0 dcl_color0 v0; mov oC0, v0";
const PS_3_0_SHARED: &str = "ps_3_0 dcl_color0 v0.xy; dcl_texcoord0 v0.zw; mov oC0, v0";
const PS_3_0_TEXCOORD: &str = "ps_3_0 dcl_texcoord0 v0; mov oC0, v0";
const PS_3_0_NORMAL: &str = "ps_3_0 dcl_normal0 v0; mov oC0, v0";
const PS_3_0_CONSTANT: &str = "ps_3_0 mov oC0, c0";
/// Reads `v1` with no `dcl`: `ps_3_0` validation requires one, the parser accepts the stream.
const PS_3_0_SUBROUTINE: &str = "ps_3_0 call l0; l0: mov oC0, v1; mov oDepth, c0.x";
const PS_3_0_VPOS: &str = "ps_3_0 dcl_position vPos; mov oC0, vPos";

/// The token stream of each test pixel shader, by name.
fn pixel_streams() -> Vec<(&'static str, Vec<u32>)> {
    let constant = def_c0();
    vec![
        (
            PS_1_1_TEX,
            vec![
                PS_1_1,
                op(OP_TEX, 1),
                dst(TEXTURE, 0, 0xF),
                op(OP_MUL, 3),
                dst(TEMP, 0, 0xF),
                src(TEXTURE, 0),
                src(INPUT, 0),
                END,
            ],
        ),
        (
            PS_1_1_TEXBEM,
            vec![
                PS_1_1,
                op(OP_TEX, 1),
                dst(TEXTURE, 0, 0xF),
                op(OP_TEXBEM, 2),
                dst(TEXTURE, 1, 0xF),
                src(TEXTURE, 0),
                op(OP_MOV, 2),
                dst(TEMP, 0, 0xF),
                src(TEXTURE, 1),
                END,
            ],
        ),
        (
            PS_1_4_TEXDEPTH,
            vec![
                PS_1_4,
                op(OP_TEX, 2),
                dst(TEMP, 0, 0xF),
                src(TEXTURE, 0),
                op(OP_PHASE, 0),
                op(OP_TEXDEPTH, 1),
                dst(TEMP, 5, 0xF),
                END,
            ],
        ),
        (
            PS_1_3_TEXM3X2DEPTH,
            vec![
                PS_1_3,
                op(OP_TEX, 1),
                dst(TEXTURE, 0, 0xF),
                op(OP_TEXM3X2PAD, 2),
                dst(TEXTURE, 1, 0xF),
                src(TEXTURE, 0),
                op(OP_TEXM3X2DEPTH, 2),
                dst(TEXTURE, 2, 0xF),
                src(TEXTURE, 0),
                op(OP_MOV, 2),
                dst(TEMP, 0, 0xF),
                src(TEXTURE, 0),
                END,
            ],
        ),
        (
            PS_1_4_TEXLD,
            vec![
                PS_1_4,
                op(OP_TEX, 2),
                dst(TEMP, 0, 0xF),
                src(TEXTURE, 0),
                op(OP_MUL, 3),
                dst(TEMP, 0, 0xF),
                src(TEMP, 0),
                src(INPUT, 0),
                END,
            ],
        ),
        (
            PS_2_0_2D,
            vec![
                PS_2_0,
                op(OP_DCL, 2),
                DCL_PLAIN,
                dst(TEXTURE, 0, 0xF),
                op(OP_DCL, 2),
                DCL_2D,
                dst(SAMPLER, 0, 0xF),
                op(OP_TEX, 3),
                dst(TEMP, 0, 0xF),
                src(TEXTURE, 0),
                src(SAMPLER, 0),
                op(OP_MOV, 2),
                dst(COLOR_OUT, 0, 0xF),
                src(TEMP, 0),
                END,
            ],
        ),
        (
            PS_2_0_CUBE_VOLUME,
            vec![
                PS_2_0,
                op(OP_DCL, 2),
                DCL_PLAIN,
                dst(TEXTURE, 0, 0xF),
                op(OP_DCL, 2),
                DCL_CUBE,
                dst(SAMPLER, 1, 0xF),
                op(OP_DCL, 2),
                DCL_VOLUME,
                dst(SAMPLER, 2, 0xF),
                op(OP_TEX, 3),
                dst(TEMP, 0, 0xF),
                src(TEXTURE, 0),
                src(SAMPLER, 1),
                op(OP_TEX, 3),
                dst(TEMP, 1, 0xF),
                src(TEXTURE, 0),
                src(SAMPLER, 2),
                op(OP_ADD, 3),
                dst(TEMP, 0, 0xF),
                src(TEMP, 0),
                src(TEMP, 1),
                op(OP_MOV, 2),
                dst(COLOR_OUT, 0, 0xF),
                src(TEMP, 0),
                END,
            ],
        ),
        (
            PS_2_0_COLOR,
            vec![
                PS_2_0,
                op(OP_DCL, 2),
                DCL_PLAIN,
                dst(INPUT, 0, 0xF),
                op(OP_MOV, 2),
                dst(COLOR_OUT, 0, 0xF),
                src(INPUT, 0),
                END,
            ],
        ),
        (
            PS_2_0_MRT,
            [
                &[PS_2_0][..],
                &constant,
                &[
                    op(OP_MOV, 2),
                    dst(COLOR_OUT, 0, 0xF),
                    src(CONST, 0),
                    op(OP_MOV, 2),
                    dst(COLOR_OUT, 1, 0xF),
                    src(CONST, 0),
                    op(OP_MOV, 2),
                    dst(COLOR_OUT, 2, 0xF),
                    src(CONST, 0),
                    END,
                ],
            ]
            .concat(),
        ),
        (
            PS_3_0_DEPTH,
            vec![
                PS_3_0,
                op(OP_DCL, 2),
                usage(USAGE_TEXCOORD, 0),
                dst(INPUT, 0, 0xF),
                op(OP_DCL, 2),
                DCL_2D,
                dst(SAMPLER, 0, 0xF),
                op(OP_TEX, 3),
                dst(TEMP, 0, 0xF),
                src(INPUT, 0),
                src(SAMPLER, 0),
                op(OP_MOV, 2),
                dst(COLOR_OUT, 0, 0xF),
                src(TEMP, 0),
                op(OP_MOV, 2),
                dst(DEPTH_OUT, 0, 0x1),
                reg(TEMP, 0),
                END,
            ],
        ),
        (
            PS_3_0_COLOR,
            vec![
                PS_3_0,
                op(OP_DCL, 2),
                usage(USAGE_COLOR, 0),
                dst(INPUT, 0, 0xF),
                op(OP_MOV, 2),
                dst(COLOR_OUT, 0, 0xF),
                src(INPUT, 0),
                END,
            ],
        ),
        (
            PS_3_0_SHARED,
            vec![
                PS_3_0,
                op(OP_DCL, 2),
                usage(USAGE_COLOR, 0),
                dst(INPUT, 0, 0x3),
                op(OP_DCL, 2),
                usage(USAGE_TEXCOORD, 0),
                dst(INPUT, 0, 0xC),
                op(OP_MOV, 2),
                dst(COLOR_OUT, 0, 0xF),
                src(INPUT, 0),
                END,
            ],
        ),
        (
            PS_3_0_TEXCOORD,
            vec![
                PS_3_0,
                op(OP_DCL, 2),
                usage(USAGE_TEXCOORD, 0),
                dst(INPUT, 0, 0xF),
                op(OP_MOV, 2),
                dst(COLOR_OUT, 0, 0xF),
                src(INPUT, 0),
                END,
            ],
        ),
        (
            PS_3_0_NORMAL,
            vec![
                PS_3_0,
                op(OP_DCL, 2),
                usage(USAGE_NORMAL, 0),
                dst(INPUT, 0, 0xF),
                op(OP_MOV, 2),
                dst(COLOR_OUT, 0, 0xF),
                src(INPUT, 0),
                END,
            ],
        ),
        (
            PS_3_0_CONSTANT,
            [
                &[PS_3_0][..],
                &constant,
                &[op(OP_MOV, 2), dst(COLOR_OUT, 0, 0xF), src(CONST, 0), END],
            ]
            .concat(),
        ),
        (
            PS_3_0_SUBROUTINE,
            [
                &[PS_3_0][..],
                &constant,
                &[
                    op(OP_CALL, 1),
                    src(LABEL, 0),
                    op(OP_RET, 0),
                    op(OP_LABEL, 1),
                    src(LABEL, 0),
                    op(OP_MOV, 2),
                    dst(COLOR_OUT, 0, 0xF),
                    src(INPUT, 1),
                    op(OP_MOV, 2),
                    dst(DEPTH_OUT, 0, 0x1),
                    reg(CONST, 0),
                    op(OP_RET, 0),
                    END,
                ],
            ]
            .concat(),
        ),
        (
            PS_3_0_VPOS,
            vec![
                PS_3_0,
                op(OP_DCL, 2),
                DCL_PLAIN,
                dst(MISC, 0, 0xF),
                op(OP_MOV, 2),
                dst(COLOR_OUT, 0, 0xF),
                src(MISC, 0),
                END,
            ],
        ),
    ]
}

/// The pixel shaders the narrowing is checked against, by name.
///
/// Together they read every field a pixel variant carries: the SM1
/// projected stages through `tex` and `texbem`, the `ps_1_4` stage that
/// ignores projection, 2D, cube and volume sampler slots, depth writes
/// through `oDepth`, the SM1 depth ops and a subroutine, colour inputs in
/// each shader model, one of them sharing its register with a texture
/// coordinate and one read inside a subroutine, an extra linked input,
/// `vPos` and several colour outputs, and next to those, shaders that read
/// none of them.
fn pixel_programs() -> Vec<(&'static str, DxsoProgram)> {
    pixel_streams()
        .into_iter()
        .map(|(name, tokens)| {
            let program = parse(&tokens).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            (name, program)
        })
        .collect()
}

/// The pixel shader of [`pixel_programs`] called `name`.
fn pixel_program(name: &str) -> DxsoProgram {
    pixel_programs()
        .into_iter()
        .find(|(each, _)| *each == name)
        .unwrap_or_else(|| panic!("no test program {name}"))
        .1
}

fn emit(ps: &DxsoProgram, key: VariantKey) -> String {
    emit_ps_programmable(ps, key).expect("emit the test program")
}

/// Every field of `key` by name, flags as their bits.
///
/// Destructures the key without a rest pattern, so a field added to
/// `VariantKey` fails to compile here until the sweep below covers it.
fn key_fields(key: &VariantKey) -> [(&'static str, u32); 17] {
    let VariantKey {
        alpha_func,
        fog_mode,
        fog_table_mode,
        linked_input_mask,
        depth_sampler_mask,
        depth_fetch_mask,
        fetch4_mask,
        fetch4_alpha_mask,
        raw_depth_red_mask,
        volume_sampler_mask,
        cube_sampler_mask,
        point_filter_mask,
        tt_projected_mask,
        color_out_mask,
        sample_mask,
        flags,
        multisampled,
        reserved: _,
    } = *key;
    [
        ("alpha_func", u32::from(alpha_func)),
        ("fog_mode", u32::from(fog_mode)),
        ("fog_table_mode", u32::from(fog_table_mode)),
        ("linked_input_mask", u32::from(linked_input_mask)),
        ("depth_sampler_mask", u32::from(depth_sampler_mask)),
        ("depth_fetch_mask", u32::from(depth_fetch_mask)),
        ("fetch4_mask", u32::from(fetch4_mask)),
        ("fetch4_alpha_mask", u32::from(fetch4_alpha_mask)),
        ("raw_depth_red_mask", u32::from(raw_depth_red_mask)),
        ("volume_sampler_mask", u32::from(volume_sampler_mask)),
        ("cube_sampler_mask", u32::from(cube_sampler_mask)),
        ("point_filter_mask", u32::from(point_filter_mask)),
        ("tt_projected_mask", u32::from(tt_projected_mask)),
        ("color_out_mask", u32::from(color_out_mask)),
        ("sample_mask", u32::from(sample_mask)),
        ("flags", u32::from(flags.bits())),
        ("multisampled", u32::from(multisampled)),
    ]
}

/// The fields `a` and `b` differ in, with both values, flags by name.
fn key_diff(a: &VariantKey, b: &VariantKey) -> String {
    let mut out: Vec<String> = key_fields(a)
        .iter()
        .zip(key_fields(b))
        .filter(|((name, x), (_, y))| *name != "flags" && x != y)
        .map(|((name, x), (_, y))| format!("{name} {x:#x} vs {y:#x}"))
        .collect();
    if a.flags != b.flags {
        out.push(format!("flags {:?} vs {:?}", a.flags, b.flags));
    }
    out.join(", ")
}

/// The kinds a draw can bind at slot 0 for the slot mask called `field`.
///
/// Builder invariants hold: depth-fetch slots are depth slots, raw-red slots
/// are depth-fetch slots, Fetch4 alpha slots are Fetch4 slots, and a slot
/// is one of volume, cube or 2D. A Fetch4 slot may carry a raw-depth format
/// too, since the bind side derives the two independently.
fn slot_kinds(field: &str) -> Vec<VariantKey> {
    let none = VariantKey::DEFAULT;
    let depth = VariantKey {
        depth_sampler_mask: 1,
        ..none
    };
    let fetch = VariantKey {
        depth_fetch_mask: 1,
        ..depth
    };
    let fetch4 = VariantKey {
        fetch4_mask: 1,
        ..none
    };
    match field {
        "depth_sampler_mask" => vec![depth],
        "depth_fetch_mask" => vec![fetch],
        "raw_depth_red_mask" => vec![VariantKey {
            raw_depth_red_mask: 1,
            ..fetch
        }],
        "fetch4_mask" => vec![
            fetch4,
            VariantKey {
                fetch4_mask: 1,
                ..depth
            },
            VariantKey {
                fetch4_mask: 1,
                ..fetch
            },
            VariantKey {
                fetch4_mask: 1,
                raw_depth_red_mask: 1,
                ..fetch
            },
        ],
        "fetch4_alpha_mask" => vec![VariantKey {
            fetch4_alpha_mask: 1,
            ..fetch4
        }],
        "volume_sampler_mask" => vec![VariantKey {
            volume_sampler_mask: 1,
            ..none
        }],
        "cube_sampler_mask" => vec![VariantKey {
            cube_sampler_mask: 1,
            ..none
        }],
        "point_filter_mask" => vec![VariantKey {
            point_filter_mask: 1,
            ..none
        }],
        _ => Vec::new(),
    }
}

/// `kind`'s slot masks moved from slot 0 to `slot`.
const fn at_slot(kind: VariantKey, slot: u16) -> VariantKey {
    VariantKey {
        depth_sampler_mask: kind.depth_sampler_mask << slot,
        depth_fetch_mask: kind.depth_fetch_mask << slot,
        raw_depth_red_mask: kind.raw_depth_red_mask << slot,
        fetch4_mask: kind.fetch4_mask << slot,
        fetch4_alpha_mask: kind.fetch4_alpha_mask << slot,
        volume_sampler_mask: kind.volume_sampler_mask << slot,
        cube_sampler_mask: kind.cube_sampler_mask << slot,
        point_filter_mask: kind.point_filter_mask << slot,
        ..kind
    }
}

/// The states `flag` takes part in, on top of `base`.
///
/// `None` for a flag the sweep has no states for, which fails the sweep.
fn flag_states(flag: VariantFlags, ps: &DxsoProgram, base: VariantKey) -> Option<Vec<VariantKey>> {
    let with = |flags: VariantFlags| VariantKey { flags, ..base };
    let states = if flag == VariantFlags::FOG_SOURCE_W {
        (1..=3)
            .map(|fog_table_mode| VariantKey {
                fog_table_mode,
                ..with(flag)
            })
            .collect()
    } else if flag == VariantFlags::SRGB_WRITE {
        // The draw keys the linear outputs among the exported ones and drops
        // the flag when every exported output is linear.
        let written = ps.color_out_mask();
        let mut states = Vec::new();
        for present in [0u8, 0b0010, 0b0110, 0b1110] {
            let exported = (present & written) | 1;
            for linear in 0..exported {
                if linear & !exported == 0 {
                    states.push(VariantKey {
                        color_out_mask: present | (linear << 4),
                        ..with(flag)
                    });
                }
            }
        }
        states
    } else if flag == VariantFlags::SAMPLE_MASK {
        [0, 1, 5]
            .map(|sample_mask| VariantKey {
                sample_mask,
                ..with(flag)
            })
            .to_vec()
    } else if flag == VariantFlags::VPOS_SCALE {
        // The encoder raises it only for a shader that reads `vPos`.
        if ps.reads_vpos() {
            vec![with(flag)]
        } else {
            Vec::new()
        }
    } else if flag == VariantFlags::FLAT_SHADE
        || flag == VariantFlags::POINT_SPRITE
        || flag == VariantFlags::NO_DEPTH_ATTACHMENT
        || flag == VariantFlags::LOD_BIAS
    {
        vec![with(flag)]
    } else {
        return None;
    };
    Some(states)
}

/// The draw states the sweep narrows for `ps`.
///
/// The default key and one field or flag moved at a time. Each is a key
/// `emit_draw` can hold before it narrows: the fields keep the invariants
/// their builders hold. `alpha_func` and `fog_mode` take the values
/// `FfState::variant_key` produces, the table-fog source moves only with
/// table fog, `linked_input_mask` sets only bits of the shader's extra
/// inputs, `point_filter_mask` only declared slots, and `sample_mask` and
/// the linear colour bits only with their flag. A projected stage is also
/// tried bound to a cube, a volume and a depth texture.
fn draw_states(ps: &DxsoProgram) -> Vec<VariantKey> {
    let base = VariantKey::DEFAULT;
    let declared = ProgramReads::of(ps).sampler_mask();
    let links = PsInputs::build(ps, u8::MAX).extras().len();
    let mut states = vec![base];
    for (field, _) in key_fields(&base) {
        let moved: Vec<VariantKey> = match field {
            "alpha_func" => (1..=8)
                .map(|alpha_func| VariantKey { alpha_func, ..base })
                .collect(),
            "fog_mode" => (1..=4)
                .map(|fog_mode| VariantKey { fog_mode, ..base })
                .collect(),
            "fog_table_mode" => (1..=3)
                .map(|fog_table_mode| VariantKey {
                    fog_table_mode,
                    ..base
                })
                .collect(),
            "linked_input_mask" => (0..links)
                .map(|bit| VariantKey {
                    linked_input_mask: 1 << bit,
                    ..base
                })
                .collect(),
            "tt_projected_mask" => (0..8)
                .flat_map(|stage| {
                    let tt = VariantKey {
                        tt_projected_mask: 1 << stage,
                        ..base
                    };
                    [
                        tt,
                        VariantKey {
                            cube_sampler_mask: 1 << stage,
                            ..tt
                        },
                        VariantKey {
                            volume_sampler_mask: 1 << stage,
                            ..tt
                        },
                        VariantKey {
                            depth_sampler_mask: 1 << stage,
                            ..tt
                        },
                    ]
                })
                .collect(),
            "color_out_mask" => [0b0010, 0b0100, 0b1000, 0b0110, 0b1110]
                .map(|color_out_mask| VariantKey {
                    color_out_mask,
                    ..base
                })
                .to_vec(),
            // The MSL never depends on the second; a test of its own compares the AIR.
            "sample_mask" | "multisampled" => Vec::new(),
            "flags" => VariantFlags::all()
                .iter()
                .flat_map(|flag| {
                    flag_states(flag, ps, base)
                        .unwrap_or_else(|| panic!("the sweep has no states for flag {flag:?}"))
                })
                .collect(),
            _ => {
                let kinds = slot_kinds(field);
                assert!(!kinds.is_empty(), "the sweep has no states for {field}");
                (0..16)
                    .filter(|&slot| field != "point_filter_mask" || declared & (1 << slot) != 0)
                    .flat_map(|slot| kinds.iter().map(move |kind| at_slot(*kind, slot)))
                    .collect()
            }
        };
        for state in moved {
            if !states.contains(&state) {
                states.push(state);
            }
        }
    }
    states
}

/// Whether an emitted pixel function reads the diffuse or specular varying.
fn reads_color(body: &str) -> bool {
    body.contains("in.color0") || body.contains("in.color1")
}

/// `ps` emitted under `key`, without a `[[flat]]` qualifier no line of it reads.
///
/// The qualifier sits on the colour inputs of the stage-in struct, which
/// every pixel shader declares; a body that reads neither colour behaves
/// the same with or without it.
fn emitted(name: &str, ps: &DxsoProgram, key: VariantKey) -> String {
    let body =
        emit_ps_programmable(ps, key).unwrap_or_else(|e| panic!("{name} under {key:?}: {e:?}"));
    if reads_color(&body) {
        body
    } else {
        body.replace(" [[flat]]", "")
    }
}

/// Narrowing keeps the MSL of every draw state and leaves no two keys with one MSL.
///
/// For each test program every draw state is narrowed with the program's
/// [`ProgramReads`]. The narrowed key must emit the same MSL as the state
/// it came from, so narrowing drops only what the program does not read,
/// and no two different narrowed keys may emit the same MSL, so it drops
/// all of that. `POINT_SPRITE` and `LOD_BIAS` stay in the sweep: each
/// changes the function signature of every program, so they never repeat a
/// body.
#[test]
fn narrowed_pixel_variants_keep_the_msl_and_drop_every_unread_field() {
    let mut failures = Vec::new();
    for (name, ps) in pixel_programs() {
        let reads = ProgramReads::of(&ps);
        let mut by_body: BTreeMap<String, VariantKey> = BTreeMap::new();
        for state in draw_states(&ps) {
            let narrowed = reads.narrow_ps_variant(state);
            let body = emitted(name, &ps, narrowed);
            if emitted(name, &ps, state) != body {
                failures.push(format!(
                    "{name}: narrowing changes the MSL ({})",
                    key_diff(&state, &narrowed)
                ));
            }
            match by_body.entry(body) {
                Entry::Vacant(entry) => {
                    entry.insert(narrowed);
                }
                Entry::Occupied(entry) if *entry.get() != narrowed => {
                    failures.push(format!(
                        "{name}: keys differing in {} emit one body",
                        key_diff(entry.get(), &narrowed)
                    ));
                }
                Entry::Occupied(_) => {}
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// `reads_color_input` agrees with the colour reads the emitter writes.
///
/// The predicate restates which input registers `PsInputs::build` and the
/// emitter's undeclared-input fallback map to a colour, so this fails when
/// either side changes alone. An SM3 colour declaration no instruction
/// reads is the one case it counts on purpose.
#[test]
fn the_colour_read_predicate_matches_the_emitted_msl() {
    for (name, ps) in pixel_programs() {
        assert_eq!(
            ps.reads_color_input(),
            reads_color(&emit(&ps, VariantKey::DEFAULT)),
            "{name}"
        );
    }
    let unread = parse(&[
        PS_3_0,
        op(OP_DCL, 2),
        usage(USAGE_COLOR, 1),
        dst(INPUT, 0, 0xF),
        op(OP_DCL, 2),
        usage(USAGE_TEXCOORD, 0),
        dst(INPUT, 1, 0xF),
        op(OP_MOV, 2),
        dst(COLOR_OUT, 0, 0xF),
        src(INPUT, 1),
        END,
    ])
    .expect("ps_3_0");
    assert!(unread.reads_color_input());
    assert!(!reads_color(&emit(&unread, VariantKey::DEFAULT)));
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
    let both = VariantFlags::NO_DEPTH_ATTACHMENT | VariantFlags::FLAT_SHADE;
    let cases: [(&str, u16, u8, u8, VariantFlags); 17] = [
        (
            PS_1_1_TEX,
            0b1,
            0b1,
            0x11,
            VariantFlags::NO_DEPTH_ATTACHMENT,
        ),
        (PS_1_1_TEXBEM, 0b11, 0b11, 0x11, both),
        (PS_1_4_TEXDEPTH, 0b1, 0, 0x11, VariantFlags::FLAT_SHADE),
        (
            PS_1_3_TEXM3X2DEPTH,
            0b1,
            0b1,
            0x11,
            VariantFlags::FLAT_SHADE,
        ),
        (
            PS_1_4_TEXLD,
            0b1,
            0,
            0x11,
            VariantFlags::NO_DEPTH_ATTACHMENT,
        ),
        (PS_2_0_2D, 0b1, 0, 0x11, both),
        (PS_2_0_CUBE_VOLUME, 0b110, 0, 0x11, both),
        (PS_2_0_COLOR, 0, 0, 0x11, VariantFlags::NO_DEPTH_ATTACHMENT),
        (PS_2_0_MRT, 0, 0, 0x77, both),
        (PS_3_0_DEPTH, 0b1, 0, 0x11, VariantFlags::FLAT_SHADE),
        (PS_3_0_COLOR, 0, 0, 0x11, VariantFlags::NO_DEPTH_ATTACHMENT),
        (PS_3_0_SHARED, 0, 0, 0x11, VariantFlags::NO_DEPTH_ATTACHMENT),
        (PS_3_0_TEXCOORD, 0, 0, 0x11, both),
        (PS_3_0_NORMAL, 0, 0, 0x11, both),
        (PS_3_0_CONSTANT, 0, 0, 0x11, both),
        (PS_3_0_SUBROUTINE, 0, 0, 0x11, VariantFlags::empty()),
        (PS_3_0_VPOS, 0, 0, 0x11, both),
    ];
    for (name, samplers, projected, color_keep, unread) in cases {
        let reads = ProgramReads::of(&pixel_program(name));
        assert_eq!(reads.sampler_mask(), samplers, "{name}: declared samplers");
        assert_eq!(reads.projected_mask, projected, "{name}: projected stages");
        assert_eq!(reads.color_out_keep, color_keep, "{name}: colour bits");
        assert_eq!(reads.unread_flags, unread, "{name}: unread flags");
        // Model 1 has no `_centroid`, and no program here declares one.
        let is_covered = !unread.contains(VariantFlags::FLAT_SHADE) && !name.starts_with("ps_1");
        assert_eq!(
            reads.multisampled_keep,
            u8::from(is_covered),
            "{name}: samples"
        );
    }
}

#[test]
fn an_sm1_depth_op_writes_depth_and_an_undeclared_sm3_input_reads_a_colour() {
    // ps_1_4 { texdepth r5 }: the op writes the fragment depth itself.
    let texdepth = parse(&[PS_1_4, op(OP_TEXDEPTH, 1), dst(TEMP, 5, 0xF), END]).expect("ps_1_4");
    assert!(texdepth.writes_depth());
    // ps_3_0 { mov oC0, v1 }: an input no `dcl` names reads colour 1.
    let undeclared = parse(&[
        PS_3_0,
        op(OP_MOV, 2),
        dst(COLOR_OUT, 0, 0xF),
        src(INPUT, 1),
        END,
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
    for name in [
        PS_3_0_DEPTH,
        PS_1_4_TEXDEPTH,
        PS_1_3_TEXM3X2DEPTH,
        PS_3_0_SUBROUTINE,
    ] {
        assert_read(name, VariantKey::DEFAULT, no_depth);
    }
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
    assert_unread(PS_1_4_TEXLD, projected(0, 0), projected(0b1, 0));
    assert_unread(PS_1_1_TEX, projected(0, 0), projected(0b10, 0));
    assert_read(PS_1_1_TEX, projected(0, 0), projected(0b1, 0));
    assert_read(PS_1_1_TEXBEM, projected(0b1, 0), projected(0b11, 0));
    // A cube takes no divide.
    assert_unread(PS_1_1_TEX, projected(0, 0b1), projected(0b1, 0b1));
}

/// A cascade keys the samples of the target where it limits its colours.
#[test]
fn a_cascade_keeps_the_samples_where_it_limits_colors() {
    let several = VariantKey {
        multisampled: 1,
        ..VariantKey::DEFAULT
    };
    for limits_colors in [false, true] {
        let reads = ProgramReads::fixed_function(0, limits_colors);
        let narrowed = reads.narrow_ps_variant(several);
        assert_eq!(narrowed.multisampled, u8::from(limits_colors));
        let flat = reads.narrow_ps_variant(VariantKey {
            flags: VariantFlags::FLAT_SHADE,
            ..several
        });
        assert_eq!(flat.multisampled, 0);
        let one = reads.narrow_ps_variant(VariantKey::DEFAULT);
        assert_eq!(one.multisampled, 0);
    }
}

#[test]
fn the_vertex_fog_formula_never_reaches_the_pixel_shader() {
    let fog = |fog_mode: u8| VariantKey {
        fog_mode,
        ..VariantKey::DEFAULT
    };
    for name in [PS_2_0_2D, PS_1_1_TEX, PS_3_0_COLOR] {
        for mode in 2..=4 {
            assert_unread(name, fog(1), fog(mode));
        }
    }
    assert_read(PS_2_0_2D, fog(0), fog(1));
    assert_read(PS_2_0_2D, fog(0), fog(3));
}

#[test]
fn an_alpha_test_that_passes_everything_keys_as_no_test() {
    let alpha = |alpha_func: u8| VariantKey {
        alpha_func,
        ..VariantKey::DEFAULT
    };
    for name in [PS_2_0_2D, PS_1_1_TEX, PS_3_0_COLOR] {
        assert_unread(name, alpha(0), alpha(8));
    }
    let ps = pixel_program(PS_2_0_2D);
    assert!(
        emit(&ps, alpha(9)).contains("if (!(true)) discard_fragment();"),
        "a value outside D3DCMPFUNC discards nothing"
    );
    let reads = ProgramReads::of(&ps);
    for func in [9, u8::MAX] {
        assert_eq!(reads.narrow_ps_variant(alpha(func)), VariantKey::DEFAULT);
    }
    assert_read(PS_2_0_2D, alpha(0), alpha(5));
    assert_read(PS_2_0_2D, alpha(1), alpha(7));
}

#[test]
fn the_keyed_alpha_function_keeps_the_tests_that_can_discard() {
    for (func, keyed) in [(0, 0), (1, 1), (3, 3), (7, 7), (8, 0), (9, 0), (u8::MAX, 0)] {
        assert_eq!(keyed_alpha_func(func), keyed, "ALPHAFUNC value {func}");
    }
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
        assert!(!reads_color(&body), "{name} reads no colour:\n{body}");
        assert_eq!(
            emit(&ps, flat).replace(" [[flat]]", ""),
            body,
            "{name}: flat shading only qualifies the unread colour inputs"
        );
    }
    for name in [
        PS_3_0_COLOR,
        PS_3_0_SHARED,
        PS_3_0_SUBROUTINE,
        PS_2_0_COLOR,
        PS_1_1_TEX,
        PS_1_4_TEXLD,
    ] {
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
        emit_vs_programmable_with(&vs, u16::MAX, 0, kinds).expect("emit vs_3_0")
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
