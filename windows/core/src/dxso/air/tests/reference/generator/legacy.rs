//! Writes random pixel shaders of model 1.
//!
//! They keep the rules of `ps_1_1` to `ps_1_4`: what a register may be after
//! `texbem` and after `phase`, how many registers of a kind an instruction or
//! a pair names, eight arithmetic slots per phase, and which modifier and
//! which lane an operand may have. A result of a sample is the coordinate of
//! one more sample at most.

use super::{
    super::super::{
        program::{
            ADD, BEM, CMP, CND, DP3, DP4, LRP, MAD, MOV, MUL, NOP, PAIRED, PHASE, Program, Reg,
            SUB, Src, TEXBEM, TEXBEML, TEXCOORD, TEXDEPTH, TEXDP3, TEXDP3TEX, TEXKILL, TEXLD,
            TEXM3X2DEPTH, TEXM3X2PAD, TEXM3X2TEX, TEXM3X3, TEXM3X3PAD, TEXM3X3SPEC, TEXM3X3TEX,
            TEXM3X3VSPEC, TEXREG2AR, TEXREG2GB, TEXREG2RGB, a, c, r, v,
        },
        scene::{Inputs, Random},
    },
    Profile, Writer, inputs,
    pixel::{INPUT_SETS, PixelShader, bind_texture, choose_features},
    writer,
};
use crate::dxso::VariantKey;

const RGB: u32 = 0b0111;
const ALPHA: u32 = 0b1000;
const ALL: u32 = 0b1111;
/// The operand modifiers by number.
const SIGNED: u32 = 4;
const BY_Z: u32 = 9;
const BY_W: u32 = 10;
const COMPLEMENT: u32 = 6;
/// Those with a sign, on their own or with another change.
const NEGATING: [u32; 3] = [1, 3, 5];
/// Constants of a pixel shader of model 1.
const CONSTANTS: usize = 8;
/// The constant with the number `cnd` compares with.
const HALF: u32 = 7;
/// Stages of `ps_1_4`; the older shaders have four.
const STAGES: usize = 6;
/// Arithmetic instructions of a phase.
const SLOTS: usize = 8;

/// The opcodes the generator writes for `ps_1_1` to `ps_1_4`.
pub fn opcodes(minor: u32) -> Vec<u32> {
    let mut all = vec![
        NOP, MOV, ADD, SUB, MUL, MAD, LRP, DP3, CND, TEXCOORD, TEXLD, TEXKILL,
    ];
    if minor == 4 {
        all.extend([PHASE, BEM, TEXDEPTH]);
    } else {
        all.extend([
            TEXBEM,
            TEXBEML,
            TEXREG2AR,
            TEXREG2GB,
            TEXM3X2PAD,
            TEXM3X2TEX,
            TEXM3X3PAD,
            TEXM3X3TEX,
            TEXM3X3SPEC,
            TEXM3X3VSPEC,
        ]);
    }
    if minor > 1 {
        all.extend([CMP, DP4]);
    }
    if matches!(minor, 2 | 3) {
        all.extend([TEXREG2RGB, TEXDP3, TEXDP3TEX, TEXM3X3]);
    }
    if minor == 3 {
        all.push(TEXM3X2DEPTH);
    }
    all
}

/// The opcodes of the three stages behind the first one, for one shader after the other.
///
/// Each opcode is in a plan, so that all of them have about the same share of
/// the few seeds of the quick run.
const fn plans(minor: u32) -> &'static [&'static [u32]] {
    match minor {
        1 => &[
            &[TEXM3X3TEX],
            &[TEXM3X3SPEC],
            &[TEXM3X3VSPEC],
            &[TEXM3X2TEX, TEXBEM],
            &[TEXM3X2TEX, TEXBEML],
            &[TEXREG2AR, TEXREG2GB, TEXBEM],
            &[TEXREG2AR, TEXKILL, TEXLD],
        ],
        2 => &[
            &[TEXM3X3],
            &[TEXM3X3TEX],
            &[TEXM3X3SPEC],
            &[TEXM3X3VSPEC],
            &[TEXM3X2TEX, TEXBEM],
            &[TEXREG2AR, TEXREG2GB, TEXBEML],
            &[TEXREG2RGB, TEXDP3, TEXDP3TEX],
            &[TEXKILL, TEXLD, TEXCOORD],
        ],
        _ => &[
            &[TEXM3X3],
            &[TEXM3X3TEX],
            &[TEXM3X3SPEC],
            &[TEXM3X3VSPEC],
            &[TEXM3X2TEX, TEXBEM],
            &[TEXM3X2DEPTH, TEXBEML],
            &[TEXREG2AR, TEXREG2GB, TEXREG2RGB],
            &[TEXDP3, TEXDP3TEX, TEXKILL],
        ],
    }
}

/// The registers an instruction or a pair names, of which it may name only a few.
#[derive(Default)]
struct Ports {
    constants: Vec<u32>,
    textures: Vec<u32>,
}

struct Legacy<'a> {
    writer: Writer<'a>,
    minor: u32,
    /// Temporaries the shader may still use.
    temporaries: u32,
    /// Those with a number in every lane, one bit each.
    whole: u32,
    /// Those with a number in the first three lanes.
    colored: u32,
    /// Texture registers arithmetic may read.
    textures: u32,
    /// Texture registers a texture instruction may read.
    addressing: u32,
    /// Registers last written with a limit.
    limited: Vec<Reg>,
    /// The lane `ps_1_4` takes as the third one of each coordinate.
    third: [u32; STAGES],
    /// Arithmetic slots left in the phase.
    slots: usize,
    /// Whether the colours are readable: in `ps_1_4` only behind `phase`.
    has_colors: bool,
    /// The uses of `_dz` left.
    divisions: usize,
    /// Stages sampled with two numbers an instruction computes, one bit each.
    flat: u16,
    /// Those sampled with a direction or a place in a volume.
    spatial: u16,
}

const fn is_bump(opcode: u32) -> bool {
    matches!(opcode, TEXBEM | TEXBEML)
}

/// Whether the operand of a texture instruction may be `_bx2`.
const fn takes_signed(opcode: u32, minor: u32) -> bool {
    match opcode {
        TEXBEM | TEXBEML | TEXREG2AR | TEXREG2GB => false,
        TEXREG2RGB | TEXDP3 | TEXDP3TEX => minor > 1,
        _ => true,
    }
}

/// The indices below `end` whose bit is set.
fn indices(mask: u32, end: u32) -> Vec<u32> {
    (0..end).filter(|index| mask & (1 << index) != 0).collect()
}

impl Legacy<'_> {
    /// The texture instructions of `ps_1_1` to `ps_1_3`, by the plan of the seed.
    fn address(&mut self, seed: u64) {
        let opcode = self.writer.pick(&[TEXCOORD, TEXLD, TEXLD]);
        self.load(opcode, 0);
        let plans = plans(self.minor);
        let at = seed % u64::try_from(plans.len()).expect("a small number");
        let mut plan = plans[usize::try_from(at).expect("a small number")].to_vec();
        let first = self.writer.random.below(plan.len());
        plan.rotate_left(first);
        // Nothing reads the result of a bump, or its operand once more.
        plan.sort_by_key(|opcode| is_bump(*opcode));
        let mut stage = 1;
        for opcode in plan {
            stage += self.address_stage(opcode, stage);
        }
    }

    /// Write an instruction that reads nothing but the coordinate of its stage.
    fn load(&mut self, opcode: u32, stage: u32) {
        self.writer.op(opcode, a(stage).all(), &[]);
        if opcode != TEXKILL {
            self.textures |= 1 << stage;
            self.addressing |= 1 << stage;
        }
    }

    /// The operand of a texture instruction: a register loaded before.
    fn loaded(&mut self, opcode: u32) -> Src {
        let index = self.writer.pick(&indices(self.addressing, 4));
        if is_bump(opcode) {
            self.textures &= !(1 << index);
        }
        let source = a(index).read();
        if takes_signed(opcode, self.minor) && self.writer.one_in(2) {
            source.modifier(SIGNED)
        } else {
            source
        }
    }

    /// Write the instructions that end with `opcode`; returns the stages they take.
    fn address_stage(&mut self, opcode: u32, stage: u32) -> u32 {
        if matches!(opcode, TEXCOORD | TEXLD | TEXKILL) {
            self.load(opcode, stage);
            return 1;
        }
        let source = self.loaded(opcode);
        let (padding, taken) = match opcode {
            TEXM3X2TEX | TEXM3X2DEPTH => (TEXM3X2PAD, 2),
            TEXM3X3 | TEXM3X3TEX | TEXM3X3SPEC | TEXM3X3VSPEC => (TEXM3X3PAD, 3),
            _ => (NOP, 1),
        };
        let last = stage + taken - 1;
        for row in stage..last {
            self.writer.op(padding, a(row).all(), &[source]);
        }
        let mut sources = vec![source];
        if opcode == TEXM3X3SPEC {
            sources.push(c(self.writer.index(CONSTANTS)).read());
        }
        self.writer.op(opcode, a(last).all(), &sources);
        match opcode {
            TEXBEM | TEXBEML | TEXM3X2TEX | TEXREG2AR | TEXREG2GB | TEXDP3TEX => {
                self.flat |= 1 << last;
            }
            TEXM3X3TEX | TEXM3X3SPEC | TEXM3X3VSPEC => self.spatial |= 1 << last,
            _ => {}
        }
        // The brightness takes a slot of the arithmetic.
        self.slots -= usize::from(opcode == TEXBEML);
        // The register of a depth is gone afterwards.
        if opcode != TEXM3X2DEPTH {
            self.textures |= 1 << last;
        }
        taken
    }

    /// An interpolated coordinate of `ps_1_4`, and whether it is divided.
    fn coordinate(&mut self) -> (Src, bool) {
        let index = self.writer.index(STAGES);
        let third = self.third[usize::try_from(index).expect("a stage")];
        let source = a(index).swizzle([0, 1, third, third]);
        // The division by the last lane goes with a coordinate read as .xyw.
        if third == 3 && self.writer.one_in(2) {
            (source.modifier(BY_W), true)
        } else {
            (source, false)
        }
    }

    /// The texture instructions of a phase of `ps_1_4` behind the `count` it has.
    ///
    /// `earlier` are temporaries of the first phase.
    fn address_registers(&mut self, earlier: u32, mut count: u32) {
        /// The texture instructions a phase has room for.
        const MOST: u32 = 6;
        let mut earlier = indices(earlier, self.temporaries);
        let mut tested_register = None;
        if !earlier.is_empty() && self.writer.one_in(4) {
            let index = self.writer.pick(&earlier);
            let tested = if self.writer.one_in(2) {
                a(self.writer.index(STAGES))
            } else {
                tested_register = Some(index);
                r(index)
            };
            self.writer.op(TEXKILL, tested.all(), &[]);
            count += 1;
        }
        for index in 0..self.temporaries {
            // An instruction names a stage once, and reads none of this block.
            if tested_register == Some(index) || self.writer.one_in(2) || count == MOST {
                continue;
            }
            count += 1;
            let bit = 1 << index;
            if !earlier.is_empty() && self.writer.one_in(2) {
                let source = r(self.writer.pick(&earlier)).swizzle([0, 1, 2, 2]);
                let is_divided = self.divisions > 0 && self.writer.one_in(3);
                let source = if is_divided {
                    self.divisions -= 1;
                    self.flat |= 1 << index;
                    source.modifier(BY_Z)
                } else {
                    source
                };
                self.writer.op(TEXLD, r(index).all(), &[source]);
                self.whole |= bit;
                self.colored |= bit;
                earlier.retain(|&register| register != index);
                continue;
            }
            earlier.retain(|&register| register != index);
            let (source, is_divided) = self.coordinate();
            if self.writer.one_in(4) {
                // The other lanes of the register are undefined.
                self.whole &= !bit;
                let mask = if is_divided { 0b0011 } else { RGB };
                self.writer.op(TEXCOORD, r(index).write(mask), &[source]);
                self.colored = if is_divided {
                    self.colored & !bit
                } else {
                    self.colored | bit
                };
            } else {
                if is_divided {
                    self.flat |= 1 << index;
                }
                self.writer.op(TEXLD, r(index).all(), &[source]);
                self.whole |= bit;
                self.colored |= bit;
            }
        }
    }

    /// An operand of an instruction that writes `mask`.
    fn operand(&mut self, mask: u32, ports: &mut Ports) -> Src {
        let is_new = self.minor == 4;
        let textures = indices(self.textures, 4);
        let whole = indices(self.whole, self.temporaries);
        let choice = self.writer.random.below(8);
        let register = match choice {
            0 | 1 => {
                let index = if ports.constants.len() == 2 {
                    self.writer.pick(&ports.constants)
                } else {
                    self.writer.index(CONSTANTS)
                };
                if !ports.constants.contains(&index) {
                    ports.constants.push(index);
                }
                c(index)
            }
            2 if self.has_colors => v(self.writer.index(2)),
            3..6 if !textures.is_empty() => {
                let index = if ports.textures.len() == 2 {
                    self.writer.pick(&ports.textures)
                } else {
                    self.writer.pick(&textures)
                };
                if !ports.textures.contains(&index) {
                    ports.textures.push(index);
                }
                a(index)
            }
            _ => r(self.writer.pick(&whole)),
        };
        let source = match self.writer.random.below(4) {
            0 => register.lane(3),
            1 if is_new => register.lane(self.writer.index(4)),
            // The older shaders have the blue lane for a result of alpha.
            1 if mask == ALPHA => register.lane(2),
            _ => register.read(),
        };
        if choice < 2 || self.writer.one_in(2) {
            return source;
        }
        // _x2 came with ps_1_4.
        let modifier = 1 + self.writer.index(if is_new { 8 } else { 6 });
        // The older shaders negate no result that has a limit.
        let is_limited = self.limited.iter().any(|&limited| source.reads(limited));
        if is_limited && !is_new && NEGATING.contains(&modifier) {
            source
        } else {
            source.modifier(modifier)
        }
    }

    /// The register an arithmetic instruction writes.
    fn target(&mut self, opcode: u32, sources: &[Src]) -> Option<Reg> {
        // The older `cmp` and `dp4` write none of their operands.
        let is_apart = matches!(opcode, CMP | DP4) && self.minor < 4;
        let mut free = |mut registers: Vec<Reg>| {
            registers.retain(|&register| {
                !is_apart || sources.iter().all(|source| !source.reads(register))
            });
            (!registers.is_empty()).then(|| self.writer.pick(&registers))
        };
        let textures = free(indices(self.textures, 4).into_iter().map(a).collect());
        let temporaries = free((0..self.temporaries).map(r).collect());
        if self.writer.one_in(5) {
            textures.or(temporaries)
        } else {
            temporaries.or(textures)
        }
    }

    /// Note that a register has a number in the lanes of `mask`.
    fn note(&mut self, register: Reg, mask: u32, is_limited: bool) {
        let name = register.read();
        if mask == ALL {
            let mut temporaries = 0..self.temporaries;
            if let Some(index) = temporaries.find(|&index| name.reads(r(index))) {
                self.whole |= 1 << index;
            }
        }
        if is_limited || mask == ALL {
            self.limited.retain(|&limited| !name.reads(limited));
        }
        if is_limited {
            self.limited.push(register);
        }
    }

    /// Add an arithmetic instruction; returns the slots it takes.
    fn arithmetic(&mut self, mask: u32, ports: &mut Ports, pair: Option<bool>) -> usize {
        let mut choices = vec![
            (MOV, 1),
            (ADD, 2),
            (SUB, 2),
            (MUL, 2),
            (MAD, 3),
            (LRP, 3),
            (CND, 3),
            (CND, 3),
        ];
        if mask != ALPHA {
            choices.extend([(DP3, 2); 2]);
        }
        if self.minor > 1 {
            choices.push((CMP, 3));
            if pair.is_none() && mask == ALL {
                choices.extend([(DP4, 2); 4]);
            }
        }
        let (mut opcode, count) = self.writer.pick(&choices);
        let mut sources: Vec<_> = (0..count).map(|_| self.operand(mask, ports)).collect();
        if opcode == LRP && sources[0].is_modified() {
            sources[0] = sources[0].unmodified().modifier(COMPLEMENT);
        }
        let register = self.target(opcode, &sources).unwrap_or_else(|| {
            // Its operands are all the registers there are.
            opcode = if opcode == CMP { MAD } else { ADD };
            r(0)
        });
        let mut slots = 1 + usize::from(matches!(opcode, CMP | DP4) && self.minor < 4);
        if opcode == CND && self.minor < 4 {
            sources[0] = r(0).lane(3);
            if pair.is_none() && self.writer.one_in(3) {
                self.writer.op(MOV, r(0).write(ALPHA), &[c(HALF).read()]);
                slots += 1;
            }
        } else if opcode == CND && ports.constants.len() < 2 && self.writer.one_in(3) {
            ports.constants.push(HALF);
            sources[0] = c(HALF).read();
        }
        // The bits of _x2, _x4 and _d2, and in ps_1_4 _x8, _d8 and _d4.
        let shifts: &[u32] = if self.minor == 4 {
            &[0, 0, 0, 1, 2, 3, 15, 14, 13]
        } else {
            &[0, 0, 0, 1, 2, 15]
        };
        let dst = register.write(mask).shift(self.writer.pick(shifts));
        let is_limited = self.writer.one_in(3);
        let dst = if is_limited { dst.saturate() } else { dst };
        self.note(register, mask, is_limited);
        let paired = if pair == Some(true) { PAIRED } else { 0 };
        self.writer.op(opcode | paired, dst, &sources);
        slots
    }

    /// Up to `count` instructions and pairs, as far as the slots go.
    fn calculate(&mut self, count: usize) {
        for _ in 0..count {
            // The longest takes two.
            if self.slots < 2 {
                return;
            }
            if self.writer.one_in(8) {
                self.writer.bare(NOP, &[]);
            }
            let mut ports = Ports::default();
            self.slots -= if self.writer.one_in(2) {
                let [first, second] = self.writer.pick(&[[RGB, ALPHA], [ALPHA, RGB]]);
                let before = self.arithmetic(first, &mut ports, Some(false));
                before.max(self.arithmetic(second, &mut ports, Some(true)))
            } else {
                let mask = if self.minor == 4 && self.writer.one_in(3) {
                    1 + self.writer.index(15)
                } else {
                    self.writer.pick(&[ALL, ALL, RGB, ALPHA])
                };
                self.arithmetic(mask, &mut ports, None)
            };
        }
    }

    /// Give `r0`, and some of the other temporaries, a number in every lane.
    fn start(&mut self) {
        for index in 0..self.temporaries {
            let bit = 1 << index;
            let is_wanted = index == 0 || self.slots > 5 && self.writer.one_in(3);
            if self.whole & bit != 0 || !is_wanted {
                continue;
            }
            let mask = if self.colored & bit != 0 { ALPHA } else { ALL };
            let value = c(self.writer.index(CONSTANTS)).read();
            self.writer.op(MOV, r(index).write(mask), &[value]);
            self.whole |= bit;
            self.colored |= bit;
            self.slots -= 1;
        }
    }

    /// The texture registers the end of the shader adds to `r0`: the last one and another.
    ///
    /// The arithmetic reads few of them, so most texture instructions would not
    /// count without this. In `ps_1_4` their results are temporaries.
    fn shown(&mut self) -> Vec<u32> {
        let mut loaded = indices(self.textures, 4);
        let Some(last) = loaded.pop() else {
            return Vec::new();
        };
        if loaded.is_empty() {
            return vec![last];
        }
        vec![self.writer.pick(&loaded), last]
    }

    /// The phases of `ps_1_4`; without a `phase` a shader is all second phase.
    fn phases(&mut self) {
        let mut earlier = 0;
        let mut used = 0;
        if !self.writer.one_in(4) {
            self.has_colors = false;
            self.address_registers(0, 0);
            self.start();
            if self.writer.one_in(2) {
                let base = self.operand(RGB, &mut Ports::default());
                let offset = r(self.writer.pick(&indices(self.whole, self.temporaries))).read();
                let index = self.writer.index(STAGES);
                self.writer.op(BEM, r(index).write(0b0011), &[base, offset]);
                self.slots -= 2;
            }
            let count = self.writer.random.below(4);
            self.calculate(count);
            self.writer.bare(PHASE, &[]);
            self.has_colors = true;
            self.slots = SLOTS;
            // The last lane of a temporary does not outlive the phase.
            self.colored |= self.whole;
            self.whole = 0;
            earlier = self.colored;
            if self.colored & (1 << 5) != 0 && !self.writer.one_in(3) {
                self.writer.op(TEXDEPTH, r(5).all(), &[]);
                used = 1;
                // The register is gone afterwards.
                self.temporaries = 5;
            }
        }
        self.address_registers(earlier, used);
    }
}

/// Coordinates that are the same on the whole target, off the edges of the texels.
///
/// Every sample is of the top level then, whatever it is computed from. The
/// last lane is one the stage may divide by, zero among them.
fn hold_still(inputs: &mut Inputs, random: &mut Random) {
    for index in 0..STAGES {
        let mut lane = || {
            let step = u16::try_from(random.below(40)).expect("a small number");
            (f32::from(step) - 9.5) / 16.0
        };
        let [x, y, z] = [lane(), lane(), lane()];
        let w = [1.0, 1.0, 2.0, 0.5, -1.0, 0.0][random.below(6)];
        inputs.set_coordinate(index, [x, y, z, w]);
    }
}

/// Bind a texture with the lanes the instruction of its stage computes.
///
/// D3D9 names a 2D texture for two numbers, and a cube or a volume for three.
/// It does not say what an instruction draws from another one. A coordinate
/// that `_dz` or `_dw` divides has two defined lanes.
const fn fit_textures(variant: &mut VariantKey, [flat, spatial]: [u16; 2], seed: u64) {
    variant.cube_sampler_mask &= !flat;
    variant.volume_sampler_mask &= !flat;
    let wrong = spatial & !(variant.cube_sampler_mask | variant.volume_sampler_mask);
    if (seed / 8).is_multiple_of(2) {
        variant.cube_sampler_mask |= wrong;
    } else {
        variant.volume_sampler_mask |= wrong;
    }
    variant.point_filter_mask &= !wrong;
    variant.depth_sampler_mask &= !wrong;
    variant.depth_fetch_mask &= !wrong;
    variant.raw_depth_red_mask &= !wrong;
    variant.fetch4_mask &= !wrong;
    variant.fetch4_alpha_mask &= !wrong;
}

pub fn pixel(profile: Profile, minor: u32, seed: u64) -> PixelShader {
    // Other shaders for each version, as most of them would be valid in all.
    let mut random = Random::new(seed * 5 + u64::from(minor));
    let random = &mut random;
    let set = 1 + seed % INPUT_SETS;
    let mut inputs = inputs(set, random);
    if set.is_multiple_of(2) {
        hold_still(&mut inputs, &mut Random::new(set));
    }
    let mut program = profile.header();
    for index in 0..CONSTANTS {
        // Some are outside the range model 1 has.
        inputs.set(index, [(); 4].map(|()| random.operand()));
        let index = u32::try_from(index).expect("a constant");
        if index != HALF && random.below(5) == 0 {
            let row = [(); 4].map(|()| random.operand());
            program = program.define(index, row);
        }
    }
    inputs.set(CONSTANTS - 1, [0.5; 4]);
    let mut variant = VariantKey::default();
    for stage in 0..STAGES {
        bind_texture(stage, &mut variant, random);
        if random.below(4) == 0 {
            variant.tt_projected_mask |= 1 << stage;
        }
    }
    let third = [(); STAGES].map(|()| [2, 3][random.below(2)]);
    let mut legacy = Legacy {
        writer: writer(profile, random),
        minor,
        temporaries: if minor == 4 { 6 } else { 2 },
        whole: 0,
        colored: 0,
        textures: 0,
        addressing: 0,
        limited: Vec::new(),
        third,
        slots: SLOTS,
        has_colors: true,
        divisions: 2,
        flat: 0,
        spatial: 0,
    };
    if minor == 4 {
        legacy.phases();
    } else {
        legacy.address(seed);
    }
    legacy.start();
    let shown = legacy.shown();
    legacy.slots -= shown.len();
    let count = 1 + legacy.writer.random.below(7);
    legacy.calculate(count);
    for index in shown {
        let sources = [r(0).read(), a(index).read()];
        legacy.writer.op(ADD, r(0).all(), &sources);
    }
    let Legacy { flat, spatial, .. } = legacy;
    let body: Program = legacy.writer.program;
    fit_textures(&mut variant, [flat, spatial], seed);
    choose_features(&mut variant, false, random);
    PixelShader {
        program: program.append(&body),
        set,
        variant,
        inputs,
    }
}
