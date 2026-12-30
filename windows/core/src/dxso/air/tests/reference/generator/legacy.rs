//! Writes random pixel shaders of model 1.
//!
//! They keep the rules of `ps_1_1` to `ps_1_4`: what a register may be after
//! `texbem` and after `phase`, how many registers of a kind an instruction or
//! a pair names, eight arithmetic slots per phase, and which modifier and
//! which lane an operand may have.

use super::{
    super::super::{
        program::{
            ADD, BEM, CMP, CND, DP3, DP4, Dst, LRP, MAD, MOV, MUL, NOP, PAIRED, PHASE, Program,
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
/// Constants of a pixel shader of model 1.
const CONSTANTS: usize = 8;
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
    /// Texture registers `texbem` read, which only another one may read again.
    perturbing: u32,
    /// The lane `ps_1_4` takes as the third one of each coordinate.
    third: [u32; STAGES],
    /// Arithmetic slots left in the phase.
    slots: usize,
    /// Whether the colours are readable: in `ps_1_4` only behind `phase`.
    has_colors: bool,
    /// The uses of `_dz` left.
    divisions: usize,
}

/// The indices below `end` whose bit is set.
fn indices(mask: u32, end: u32) -> Vec<u32> {
    (0..end).filter(|index| mask & (1 << index) != 0).collect()
}

impl Legacy<'_> {
    /// The texture instructions of `ps_1_1` to `ps_1_3`.
    fn address(&mut self) {
        let end = self.writer.pick(&[1, 2, 3, 4, 4, 4]);
        let mut stage = 0;
        while stage < end {
            stage += self.address_stage(stage);
        }
    }

    /// A texture register loaded before `stage`, or `None` without one.
    fn loaded(&mut self, stage: u32, is_perturbing: bool) -> Option<Src> {
        let mask = if is_perturbing {
            self.textures | self.perturbing
        } else {
            self.textures
        };
        let loaded = indices(mask, stage);
        if loaded.is_empty() {
            return None;
        }
        let index = self.writer.pick(&loaded);
        if is_perturbing {
            self.textures &= !(1 << index);
            self.perturbing |= 1 << index;
        }
        // ps_1_1 has no _bx2 on the operand of a bump.
        let may_scale = self.minor > 1 || !is_perturbing;
        let source = a(index).read();
        Some(if may_scale && self.writer.one_in(2) {
            source.modifier(SIGNED)
        } else {
            source
        })
    }

    /// Write the instructions that end with a sample or a vector; returns the stages they take.
    fn address_stage(&mut self, stage: u32) -> u32 {
        // Only the second stage has room for a matrix of three behind it.
        let is_matrix = stage == 1 && self.writer.one_in(3);
        let choice = if is_matrix {
            6
        } else {
            self.writer.random.below(19)
        };
        let dst = a(stage).all();
        let source = self.loaded(stage, matches!(choice, 0..4));
        let room = 4 - stage;
        let Some(source) = source.filter(|_| choice < 16) else {
            if self.writer.one_in(12) {
                self.writer.op(TEXKILL, dst, &[]);
                return 1;
            }
            let opcode = if self.writer.one_in(3) {
                TEXCOORD
            } else {
                TEXLD
            };
            self.writer.op(opcode, dst, &[]);
            self.textures |= 1 << stage;
            return 1;
        };
        let is_later = self.minor >= 2;
        let mut taken = 1;
        match choice {
            0 | 1 => self.writer.op(TEXBEM, dst, &[source]),
            2 | 3 => self.writer.op(TEXBEML, dst, &[source]),
            4..6 if room >= 2 => {
                taken = 2;
                self.writer.op(TEXM3X2PAD, dst, &[source]);
                let last = a(stage + 1).all();
                if self.minor == 3 && self.writer.one_in(2) {
                    // Its register is gone afterwards.
                    self.writer.op(TEXM3X2DEPTH, last, &[source]);
                    return taken;
                }
                self.writer.op(TEXM3X2TEX, last, &[source]);
            }
            6..11 if room >= 3 => {
                taken = 3;
                self.writer.op(TEXM3X3PAD, dst, &[source]);
                self.writer.op(TEXM3X3PAD, a(stage + 1).all(), &[source]);
                self.transform(a(stage + 2).all(), source);
            }
            11 if is_later => self.writer.op(TEXREG2RGB, dst, &[source]),
            12 if is_later => self.writer.op(TEXDP3, dst, &[source]),
            13 if is_later => self.writer.op(TEXDP3TEX, dst, &[source]),
            14 => self.writer.op(TEXREG2AR, dst, &[source]),
            _ => self.writer.op(TEXREG2GB, dst, &[source]),
        }
        self.textures |= 1 << (stage + taken - 1);
        taken
    }

    /// The last row of a matrix of three.
    fn transform(&mut self, dst: Dst, source: Src) {
        match self.writer.random.below(4) {
            0 if self.minor >= 2 => self.writer.op(TEXM3X3, dst, &[source]),
            1 => {
                let eye = c(self.writer.index(CONSTANTS)).read();
                self.writer.op(TEXM3X3SPEC, dst, &[source, eye]);
            }
            2 => self.writer.op(TEXM3X3VSPEC, dst, &[source]),
            _ => self.writer.op(TEXM3X3TEX, dst, &[source]),
        }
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

    /// The texture instructions of a phase of `ps_1_4`; `earlier` are temporaries of the first.
    fn address_registers(&mut self, earlier: u32) {
        let earlier = indices(earlier, self.temporaries);
        if !earlier.is_empty() && self.writer.one_in(10) {
            let index = self.writer.pick(&earlier);
            let tested = if self.writer.one_in(2) {
                a(self.writer.index(STAGES))
            } else {
                r(index)
            };
            self.writer.op(TEXKILL, tested.all(), &[]);
        }
        for index in 0..self.temporaries {
            if self.writer.one_in(2) {
                continue;
            }
            let bit = 1 << index;
            if !earlier.is_empty() && self.writer.one_in(2) {
                let source = r(self.writer.pick(&earlier)).swizzle([0, 1, 2, 2]);
                let is_divided = self.divisions > 0 && self.writer.one_in(3);
                let source = if is_divided {
                    self.divisions -= 1;
                    source.modifier(BY_Z)
                } else {
                    source
                };
                self.writer.op(TEXLD, r(index).all(), &[source]);
                self.whole |= bit;
                self.colored |= bit;
                continue;
            }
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
        source.modifier(1 + self.writer.index(if is_new { 8 } else { 6 }))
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
            choices.push((DP3, 2));
        }
        if self.minor > 1 {
            choices.push((CMP, 3));
            if pair.is_none() && mask == ALL {
                choices.push((DP4, 2));
            }
        }
        let (opcode, count) = self.writer.pick(&choices);
        let mut sources: Vec<_> = (0..count).map(|_| self.operand(mask, ports)).collect();
        if opcode == CND && self.minor < 4 {
            sources[0] = r(0).lane(3);
        }
        let textures = indices(self.textures, 4);
        let register = if !textures.is_empty() && self.writer.one_in(5) {
            a(self.writer.pick(&textures))
        } else {
            let index = self
                .writer
                .index(usize::try_from(self.temporaries).expect("a count"));
            if mask == ALL {
                self.whole |= 1 << index;
            }
            r(index)
        };
        // The bits of _x2, _x4 and _d2, and in ps_1_4 _x8, _d8 and _d4.
        let shifts: &[u32] = if self.minor == 4 {
            &[0, 0, 0, 1, 2, 3, 15, 14, 13]
        } else {
            &[0, 0, 0, 1, 2, 15]
        };
        let dst = register.write(mask).shift(self.writer.pick(shifts));
        let dst = if self.writer.one_in(3) {
            dst.saturate()
        } else {
            dst
        };
        let paired = if pair == Some(true) { PAIRED } else { 0 };
        self.writer.op(opcode | paired, dst, &sources);
        let is_long = matches!(opcode, CMP | DP4) && self.minor < 4;
        1 + usize::from(is_long)
    }

    /// Up to `count` instructions and pairs, as far as the slots go.
    fn calculate(&mut self, count: usize) {
        for _ in 0..count {
            // The longest takes two.
            if self.slots < 2 {
                return;
            }
            if self.writer.one_in(12) {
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

    /// The phases of `ps_1_4`; without a `phase` a shader is all second phase.
    fn phases(&mut self) {
        let mut earlier = 0;
        if !self.writer.one_in(4) {
            self.has_colors = false;
            self.address_registers(0);
            self.start();
            if self.writer.one_in(2) {
                let [base, offset] = [(); 2].map(|()| self.operand(RGB, &mut Ports::default()));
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
            if self.colored & (1 << 5) != 0 && self.writer.one_in(3) {
                self.writer.op(TEXDEPTH, r(5).all(), &[]);
                // The register is gone afterwards.
                self.temporaries = 5;
            }
        }
        self.address_registers(earlier);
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
        if random.below(6) == 0 {
            let row = [(); 4].map(|()| random.operand());
            program = program.define(u32::try_from(index).expect("a constant"), row);
        }
    }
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
        perturbing: 0,
        third,
        slots: SLOTS,
        has_colors: true,
        divisions: 2,
    };
    if minor == 4 {
        legacy.phases();
    } else {
        legacy.address();
    }
    legacy.start();
    let count = 1 + legacy.writer.random.below(7);
    legacy.calculate(count);
    let body: Program = legacy.writer.program;
    choose_features(&mut variant, false, random);
    PixelShader {
        program: program.append(&body),
        set,
        variant,
        inputs,
    }
}
