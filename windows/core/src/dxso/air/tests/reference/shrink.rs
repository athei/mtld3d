//! Removes from a failing shader what its failure does not need.

use super::super::program::{
    BREAK, BREAKC, BREAKP, ELSE, ENDIF, ENDLOOP, ENDREP, IF, IFC, LABEL, LOOP, Program, REP, RET,
};

/// Opcodes that only make sense at their place in the flow.
const FLOW: [u32; 13] = [
    IF, IFC, ELSE, ENDIF, LOOP, ENDLOOP, REP, ENDREP, LABEL, RET, BREAK, BREAKC, BREAKP,
];

/// The smallest shader found that still fails.
///
/// `fails` gets shaders that may break the rules of D3D9, and returns false
/// for those.
pub fn shrink(program: Program, fails: impl Fn(&Program) -> bool) -> Program {
    let mut best = program;
    loop {
        let before = best.instructions().len();
        // From the end, so that what reads a register goes before what writes it.
        for at in (0..before).rev() {
            let instructions = best.instructions();
            let smaller = smaller(&instructions, at).into_iter();
            let mut smaller = smaller.map(|removed| best.without(&removed));
            if let Some(smaller) = smaller.find(|program| fails(program)) {
                best = smaller;
            }
        }
        if best.instructions().len() == before {
            return best;
        }
    }
}

/// The sets of instructions to try without, the larger first.
fn smaller(instructions: &[u32], at: usize) -> Vec<Vec<usize>> {
    let Some(&opcode) = instructions.get(at) else {
        return Vec::new();
    };
    if !FLOW.contains(&opcode) {
        return vec![vec![at]];
    }
    match opcode {
        IF | IFC | LOOP | REP => {
            let parts = parts(instructions, at);
            let last = *parts.last().expect("the opcode itself");
            vec![(at..=last).collect(), parts]
        }
        LABEL => {
            let body = instructions[at..].iter().position(|&opcode| opcode == RET);
            body.map(|length| (at..=at + length).collect())
                .into_iter()
                .collect()
        }
        ELSE | BREAK | BREAKC | BREAKP => vec![vec![at]],
        _ => Vec::new(),
    }
}

/// The opcode that starts a block, its `else` and its end.
fn parts(instructions: &[u32], start: usize) -> Vec<usize> {
    let mut depth = 0;
    let mut parts = Vec::new();
    for (at, opcode) in instructions.iter().enumerate().skip(start) {
        match *opcode {
            IF | IFC | LOOP | REP => depth += 1,
            ENDIF | ENDLOOP | ENDREP => depth -= 1,
            _ => {}
        }
        let is_part = match *opcode {
            ELSE => depth == 1,
            _ => at == start || depth == 0,
        };
        if is_part {
            parts.push(at);
        }
        if depth == 0 {
            break;
        }
    }
    parts
}
