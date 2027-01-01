//! Whether a shader reads only what it wrote before.
//!
//! D3D9 refuses a shader that reads a register nothing wrote. Without such a
//! rule a smaller shader fails for a value nobody defined. It refuses a label
//! without a call as well, and a call has to find its label.

use std::collections::{BTreeMap, BTreeSet};

use crate::dxso::{
    DxsoProgram, RegKind, ShaderType,
    ir::{InstrFlags, Instruction, Register, RelativeAddr, SrcOperand},
    opcode::Opcode,
};

const XY: u8 = 0b0011;
const XYZ: u8 = 0b0111;
const ALL: u8 = 0b1111;
const ALPHA: u8 = 0b1000;

/// The written lanes of registers, by kind and number.
type Lanes = BTreeMap<(RegKind, u16), u8>;

/// A block around an instruction.
// Clone: with the state it is part of.
#[derive(Clone)]
struct Block {
    start: Opcode,
    before: Lanes,
    /// What is written where the block, or its first half, does not run.
    other: Lanes,
}

/// What the instructions up to one wrote for certain.
// Clone: every subroutine starts with what the main code wrote.
#[derive(Clone)]
struct Written<'a> {
    program: &'a DxsoProgram,
    lanes: Lanes,
    blocks: Vec<Block>,
}

/// Whether every register is written before it is read, and the first output at all.
pub fn is_valid(program: &DxsoProgram) -> bool {
    let mut written = Written {
        program,
        lanes: BTreeMap::new(),
        blocks: Vec::new(),
    };
    let is_main_valid = program.instructions.iter().all(|next| written.step(next));
    let is_pixel = program.shader_type == ShaderType::Pixel;
    let first = match program.major {
        1 if is_pixel => RegKind::Temp,
        _ if is_pixel => RegKind::ColorOut,
        3 => RegKind::TexcoordOut,
        _ => RegKind::RastOut,
    };
    let is_valid = |body: &Vec<Instruction>| {
        let mut written = written.clone();
        body.iter().all(|next| written.step(next))
    };
    is_main_valid
        && written.has((first, 0), ALL)
        && program.subroutines.values().all(is_valid)
        && has_every_call(program)
}

/// Whether the labels of the calls are those of the subroutines.
fn has_every_call(program: &DxsoProgram) -> bool {
    let bodies = std::iter::once(&program.instructions).chain(program.subroutines.values());
    let calls = bodies
        .flatten()
        .filter(|instruction| matches!(instruction.opcode, Opcode::Call | Opcode::CallNz));
    let called: BTreeSet<_> = calls
        .map(|call| u32::from(call.srcs[0].reg.index))
        .collect();
    called.iter().eq(program.subroutines.keys())
}

impl Written<'_> {
    fn has(&self, name: (RegKind, u16), lanes: u8) -> bool {
        self.lanes.get(&name).copied().unwrap_or(0) & lanes == lanes
    }

    /// Whether the shader has to write a register before it reads it.
    fn is_tracked(&self, kind: RegKind) -> bool {
        let is_pixel = self.program.shader_type == ShaderType::Pixel;
        match kind {
            RegKind::Temp | RegKind::Predicate => true,
            // Up to ps_1_3 the texture instructions load these.
            RegKind::Addr => !is_pixel || self.is_first_kind(),
            _ => false,
        }
    }

    /// Whether the shader is one of `ps_1_1` to `ps_1_3`.
    fn is_first_kind(&self) -> bool {
        let program = self.program;
        program.shader_type == ShaderType::Pixel && program.major == 1 && program.minor < 4
    }

    fn has_lanes(&self, register: Register, mask: u8) -> bool {
        match register.kind {
            RegKind::Loop => self.is_within(&[Opcode::Loop]),
            kind => !self.is_tracked(kind) || self.has((kind, register.index), mask),
        }
    }

    /// Whether the register of a relative index, if there is one, has a value.
    fn may_index(&self, index: Option<RelativeAddr>) -> bool {
        index.is_none_or(|index| self.has_lanes(index.reg, 1 << index.swizzle.0[0]))
    }

    fn may_read(&self, operand: &SrcOperand) -> bool {
        let lanes = |lanes: [u8; 4]| lanes.iter().fold(0, |mask, lane| mask | (1 << lane));
        self.has_lanes(operand.reg, lanes(operand.swizzle.0)) && self.may_index(operand.rel_addr)
    }

    fn is_within(&self, starts: &[Opcode]) -> bool {
        let mut blocks = self.blocks.iter();
        blocks.any(|block| starts.contains(&block.start))
    }

    fn end_block(&mut self) {
        let Some(block) = self.blocks.pop() else {
            return;
        };
        for (name, lanes) in &mut self.lanes {
            *lanes &= block.other.get(name).copied().unwrap_or(0);
        }
    }

    /// The operands an instruction reads; `loop` only names its counter.
    fn operands(instruction: &Instruction) -> &[SrcOperand] {
        match instruction.opcode {
            Opcode::Loop => &instruction.srcs[1..],
            // The others are scratch registers.
            Opcode::Sgn => &instruction.srcs[..1],
            _ => &instruction.srcs,
        }
    }

    /// Whether an instruction may follow the ones before it.
    fn step(&mut self, instruction: &Instruction) -> bool {
        let opcode = instruction.opcode;
        let mut sources = Self::operands(instruction)
            .iter()
            .chain(&instruction.predicate);
        if !sources.all(|operand| self.may_read(operand)) {
            return false;
        }
        match opcode {
            Opcode::If | Opcode::Ifc | Opcode::Rep | Opcode::Loop => self.blocks.push(Block {
                start: opcode,
                before: self.lanes.clone(),
                other: self.lanes.clone(),
            }),
            Opcode::Else => {
                if let Some(block) = self.blocks.last_mut() {
                    block.other = std::mem::replace(&mut self.lanes, block.before.clone());
                }
            }
            Opcode::EndIf | Opcode::EndLoop | Opcode::EndRep => self.end_block(),
            Opcode::Break | Opcode::BreakC | Opcode::BreakP => {
                return self.is_within(&[Opcode::Loop, Opcode::Rep]);
            }
            // The last lane of a register does not outlive the phase.
            Opcode::Phase => {
                for lanes in self.lanes.values_mut() {
                    *lanes &= XYZ;
                }
            }
            _ => {}
        }
        let Some(dst) = instruction.dst else {
            return true;
        };
        if dst.rel_addr.is_some() {
            // Which output it writes is not known here, so none counts as written.
            return self.may_index(dst.rel_addr);
        }
        let name = (dst.reg.kind, dst.reg.index);
        match opcode {
            Opcode::TexKill if self.program.major > 1 => {
                return !self.is_tracked(name.0) || self.has(name, dst.write_mask.0);
            }
            Opcode::TexKill => return name.0 != RegKind::Temp || self.has(name, XYZ),
            Opcode::TexDepth => {
                let is_loaded = self.has(name, XY);
                self.lanes.remove(&name);
                return is_loaded;
            }
            // Their registers hold nothing a shader may read.
            Opcode::TexM3x2Pad | Opcode::TexM3x3Pad | Opcode::TexM3x2Depth => return true,
            Opcode::Sgn => {
                for scratch in &instruction.srcs[1..] {
                    self.lanes.remove(&(scratch.reg.kind, scratch.reg.index));
                }
            }
            Opcode::SinCos if self.program.major < 3 => {
                *self.lanes.entry(name).or_insert(0) &= ALPHA;
            }
            _ => {}
        }
        if !instruction.flags.contains(InstrFlags::PREDICATED) {
            *self.lanes.entry(name).or_insert(0) |= dst.write_mask.0;
        }
        true
    }
}
