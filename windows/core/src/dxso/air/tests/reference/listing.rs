//! Prints a program in the syntax of the shader assembler.

use std::fmt::Write;

use crate::dxso::{
    Declaration, DxsoProgram, RegKind,
    ir::{
        DstMods, DstOperand, InstrFlags, Instruction, Register, RelativeAddr, SrcModifier,
        SrcOperand,
    },
    link::Semantic,
    opcode::Opcode,
};

const LANES: [char; 4] = ['x', 'y', 'z', 'w'];

/// The program with its definitions and subroutines, one instruction per line.
pub fn list(program: &DxsoProgram) -> String {
    let mut text = format!(
        "{}_{}_{}\n",
        program.shader_type.prefix(),
        program.major,
        program.minor
    );
    for declaration in &program.declarations {
        let _ = match declaration {
            Declaration::Semantic {
                usage,
                usage_index,
                reg,
                mask,
                mods,
            } => {
                let place = if mods.contains(DstMods::CENTROID) {
                    "_centroid"
                } else {
                    ""
                };
                let name = Semantic::new(*usage, *usage_index).usage_name();
                writeln!(
                    text,
                    "dcl_{name}{usage_index}{place} {}{}",
                    register(*reg),
                    lanes(mask.0)
                )
            }
            Declaration::Sampler { texture_type, reg } => {
                writeln!(text, "dcl_{texture_type:?} {}", register(*reg))
            }
        };
    }
    for definition in &program.def_constants {
        let _ = writeln!(
            text,
            "def {}, {:?}",
            register(definition.reg),
            definition.value
        );
    }
    for definition in &program.def_int_constants {
        let _ = writeln!(
            text,
            "defi {}, {:?}",
            register(definition.reg),
            definition.value
        );
    }
    for definition in &program.def_bool_constants {
        let _ = writeln!(
            text,
            "defb {}, {}",
            register(definition.reg),
            definition.value
        );
    }
    let mut depth = 0;
    for instruction in &program.instructions {
        line(&mut text, instruction, &mut depth);
    }
    for (label, body) in &program.subroutines {
        let _ = writeln!(text, "label l{label}");
        let mut depth = 1;
        for instruction in body {
            line(&mut text, instruction, &mut depth);
        }
    }
    text
}

fn line(text: &mut String, instruction: &Instruction, depth: &mut usize) {
    use Opcode::{Else, EndIf, EndLoop, EndRep, If, Ifc, Loop, Rep};
    let opcode = instruction.opcode;
    if matches!(opcode, Else | EndIf | EndLoop | EndRep) {
        *depth = depth.saturating_sub(1);
    }
    let _ = write!(text, "{:1$}", "", *depth * 4);
    if matches!(opcode, If | Ifc | Else | Loop | Rep) {
        *depth += 1;
    }
    if let Some(predicate) = instruction.predicate.as_ref() {
        let _ = write!(text, "({}) ", source(predicate));
    }
    text.push_str(&format!("{opcode:?}").to_lowercase());
    for (flag, name) in [
        (InstrFlags::TEX_PROJECTED, "p"),
        (InstrFlags::TEX_BIASED, "b"),
        (InstrFlags::COISSUE, " paired"),
    ] {
        if instruction.flags.contains(flag) {
            text.push_str(name);
        }
    }
    if let Some(function) = instruction.cmp_func {
        let _ = write!(text, "_{}", format!("{function:?}").to_lowercase());
    }
    let operands = instruction.dst.into_iter().map(destination);
    let operands: Vec<_> = operands
        .chain(instruction.srcs.iter().map(source))
        .collect();
    let _ = writeln!(text, " {}", operands.join(", "));
}

fn register(Register { kind, index }: Register) -> String {
    let name = match kind {
        RegKind::Temp | RegKind::TempFloat16 => "r",
        RegKind::Input => "v",
        RegKind::Const => "c",
        // A pixel shader has texture coordinates under this kind.
        RegKind::Addr => "a",
        RegKind::RastOut => "oRast",
        RegKind::AttrOut => "oD",
        RegKind::TexcoordOut => "oT",
        RegKind::ConstInt => "i",
        RegKind::ColorOut => "oC",
        RegKind::DepthOut => "oDepth",
        RegKind::Sampler => "s",
        RegKind::Output => "o",
        RegKind::ConstBool => "b",
        RegKind::Loop => return "aL".to_owned(),
        RegKind::MiscType => return ["vPos", "vFace"][usize::from(index.min(1))].to_owned(),
        RegKind::Label => "l",
        RegKind::Predicate => "p",
    };
    format!("{name}{index}")
}

/// The lanes of a mask as a suffix, none for all of them.
fn lanes(mask: u8) -> String {
    if mask == 0b1111 {
        return String::new();
    }
    let named = LANES.iter().enumerate();
    let named = named.filter(|(lane, _)| mask & (1 << lane) != 0);
    std::iter::once('.')
        .chain(named.map(|(_, name)| *name))
        .collect()
}

fn destination(dst: DstOperand) -> String {
    let saturate = if dst.mods.contains(DstMods::SATURATE) {
        " (sat)"
    } else {
        ""
    };
    let shift = match dst.shift_scale {
        0 => String::new(),
        shift => format!(" (2^{shift})"),
    };
    format!(
        "{}{}{saturate}{shift}",
        indexed(dst.reg, dst.rel_addr.as_ref()),
        lanes(dst.write_mask.0)
    )
}

/// A register, with the one of its relative index in brackets.
fn indexed(name: Register, index: Option<&RelativeAddr>) -> String {
    let name = register(name);
    index.map_or_else(
        || name.clone(),
        |relative| {
            let lane = LANES[usize::from(relative.swizzle.0[0])];
            format!("{name}[{}.{lane}]", register(relative.reg))
        },
    )
}

fn source(src: &SrcOperand) -> String {
    let [first, rest @ ..] = src.swizzle.0;
    let swizzle: String = if rest == [1, 2, 3] && first == 0 {
        String::new()
    } else if rest == [first; 3] {
        format!(".{}", LANES[usize::from(first)])
    } else {
        let lanes = src.swizzle.0.iter().map(|&lane| LANES[usize::from(lane)]);
        std::iter::once('.').chain(lanes).collect()
    };
    let name = indexed(src.reg, src.rel_addr.as_ref());
    let operand = format!("{name}{swizzle}");
    match src.modifier {
        SrcModifier::None => operand,
        SrcModifier::Neg => format!("-{operand}"),
        SrcModifier::Not => format!("!{operand}"),
        SrcModifier::Abs => format!("|{operand}|"),
        SrcModifier::AbsNeg => format!("-|{operand}|"),
        modifier => format!("{operand} ({modifier:?})"),
    }
}
