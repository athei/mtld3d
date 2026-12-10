use std::{
    collections::{BTreeMap, btree_map::Entry},
    fs,
    path::{Path, PathBuf},
};

use super::{
    DxsoProgram, ProgramReads, VariantFlags, VariantKey, emit_ps_programmable, link::PsInputs,
    parse,
};

const PS_1_1: u32 = 0xFFFF_0101;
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

const OP_MOV: u32 = 1;
const OP_ADD: u32 = 2;
const OP_MUL: u32 = 5;
const OP_DCL: u32 = 31;
/// `texld`, and `tex` in `ps_1_0` to `ps_1_3`.
const OP_TEX: u32 = 66;
const OP_TEXBEM: u32 = 67;
const OP_DEF: u32 = 81;

/// The `dcl` usage token of a sampler: `D3DSTT_2D`, `D3DSTT_CUBE`, `D3DSTT_VOLUME`.
const DCL_2D: u32 = 0x9000_0000;
const DCL_CUBE: u32 = 0x9800_0000;
const DCL_VOLUME: u32 = 0xA000_0000;
/// The `dcl` usage token of a `ps_2_0` input, which carries no semantic.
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

/// The pixel shaders the narrowing is checked against, by name.
///
/// Together they read every field a pixel variant carries: the SM1
/// projected stages through `tex` and `texbem`, the `ps_1_4` stage that
/// ignores projection, 2D, cube and volume sampler slots, a depth write,
/// colour inputs in each shader model, extra linked inputs and several
/// colour outputs, and next to those, shaders that read none of them.
pub(super) fn pixel_programs() -> Vec<(&'static str, DxsoProgram)> {
    let constant = def_c0();
    let streams: Vec<(&'static str, Vec<u32>)> = vec![
        (
            "ps_1_1 tex t0; mul r0, t0, v0",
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
            "ps_1_1 tex t0; texbem t1, t0; mov r0, t1",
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
            "ps_1_4 texld r0, t0; mul r0, r0, v0",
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
            "ps_2_0 dcl_2d s0; texld r0, t0, s0",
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
            "ps_2_0 dcl_cube s1; dcl_volume s2; texld both",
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
            "ps_2_0 dcl v0; mov oC0, v0",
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
            "ps_2_0 mov oC0..oC2, c0",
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
            "ps_3_0 texld r0, v0, s0; mov oDepth, r0.x",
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
            "ps_3_0 dcl_color0 v0; mov oC0, v0",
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
            "ps_3_0 dcl_texcoord0 v0; mov oC0, v0",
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
            "ps_3_0 dcl_normal0 v0; mov oC0, v0",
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
            "ps_3_0 mov oC0, c0",
            [
                &[PS_3_0][..],
                &constant,
                &[op(OP_MOV, 2), dst(COLOR_OUT, 0, 0xF), src(CONST, 0), END],
            ]
            .concat(),
        ),
    ];
    streams
        .into_iter()
        .map(|(name, tokens)| {
            let program = parse(&tokens).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            (name, program)
        })
        .collect()
}

/// The pixel shader of [`pixel_programs`] called `name`.
pub(super) fn pixel_program(name: &str) -> DxsoProgram {
    pixel_programs()
        .into_iter()
        .find(|(each, _)| *each == name)
        .unwrap_or_else(|| panic!("no test program {name}"))
        .1
}

/// Every field of `key` by name, flags as their bits.
///
/// Destructures the key without a rest pattern, so a field added to
/// `VariantKey` fails to compile here until the sweep below covers it.
fn key_fields(key: &VariantKey) -> [(&'static str, u32); 16] {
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
    ]
}

/// The fields `a` and `b` differ in, with both values, flags by name.
pub(super) fn key_diff(a: &VariantKey, b: &VariantKey) -> String {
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
/// their builders hold. `alpha_func` and `fog_mode` take the
/// values `FfState::variant_key` produces, the table-fog source moves only
/// with table fog, `linked_input_mask` sets only bits of the shader's extra
/// inputs, `point_filter_mask` only declared slots, and `sample_mask` and
/// the linear colour bits only with their flag.
fn draw_states(ps: &DxsoProgram) -> Vec<VariantKey> {
    let base = VariantKey::DEFAULT;
    let declared = ProgramReads::of(ps).sampler_mask();
    let links = PsInputs::build(ps, u8::MAX).extras().len();
    let mut states = vec![base];
    for (field, _) in key_fields(&base) {
        let moved: Vec<VariantKey> = match field {
            "alpha_func" => (1..=7)
                .map(|alpha_func| VariantKey { alpha_func, ..base })
                .collect(),
            "fog_mode" => vec![VariantKey {
                fog_mode: 1,
                ..base
            }],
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
                    ]
                })
                .collect(),
            "color_out_mask" => [0b0010, 0b0100, 0b1000, 0b0110, 0b1110]
                .map(|color_out_mask| VariantKey {
                    color_out_mask,
                    ..base
                })
                .to_vec(),
            "sample_mask" => Vec::new(),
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

/// `ps` emitted under `key`, without a `[[flat]]` qualifier no line of it reads.
///
/// The qualifier sits on the colour inputs of the stage-in struct, which
/// every pixel shader declares; a body that reads neither colour behaves
/// the same with or without it.
fn emitted(name: &str, ps: &DxsoProgram, key: VariantKey) -> String {
    let body =
        emit_ps_programmable(ps, key).unwrap_or_else(|e| panic!("{name} under {key:?}: {e:?}"));
    if body.contains("in.color0") || body.contains("in.color1") {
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

/// Module paths an emitter source may name, and where their source files live.
const MODULE_ROOTS: [(&str, &str); 2] = [
    ("crate::", "src/"),
    ("mtld3d_shared::", "../../unix/shared/src/"),
];

/// The emitter sources `build.rs` hashes: `src/dxso.rs` and everything under `src/dxso`.
fn emitter_sources(root: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).expect("read emitter source directory") {
            let path = entry.expect("emitter source entry").path();
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .expect("source name");
            if stem == "tests" || stem.ends_with("_tests") {
                continue;
            }
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }
    let mut out = vec![root.join("src/dxso.rs")];
    walk(&root.join("src/dxso"), &mut out);
    out
}

/// Every module outside `dxso` that the emitter names is in the emitter fingerprint.
///
/// A cached MSL library is reused while the fingerprint is unchanged, so a
/// value the emitter writes into MSL from a source `build.rs` does not hash
/// leaves stale libraries in every cache when only that source changes.
/// `mtld3d_types` is not checked: it holds D3D9 ABI constants, whose values
/// are fixed.
#[test]
fn every_module_the_emitter_names_is_fingerprinted() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let build = fs::read_to_string(root.join("build.rs")).expect("read build.rs");
    let mut missing = Vec::new();
    for path in emitter_sources(root) {
        let text = fs::read_to_string(&path).expect("read emitter source");
        let code = text
            .lines()
            .map(str::trim_start)
            .filter(|line| !line.starts_with("//"));
        for line in code {
            for (prefix, dir) in MODULE_ROOTS {
                for (at, _) in line.match_indices(prefix) {
                    let rest = &line[at + prefix.len()..];
                    assert!(
                        !rest.starts_with('{'),
                        "{}: name each `{prefix}` module on its own path so this check sees it",
                        path.display()
                    );
                    let module: String = rest
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    // A macro or a root item names no module source.
                    if module == "dxso" || !rest[module.len()..].starts_with("::") {
                        continue;
                    }
                    if !build.contains(&format!("\"{dir}{module}.rs\"")) {
                        missing.push(format!("{}: {prefix}{module}", path.display()));
                    }
                }
            }
        }
    }
    assert!(
        missing.is_empty(),
        "emitter sources name modules the fingerprint does not hash: {missing:#?}"
    );
}
