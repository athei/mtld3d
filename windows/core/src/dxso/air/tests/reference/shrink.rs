//! Removes from a failing shader what its failure does not need.
//!
//! What is left still follows the rules of the generator, so its difference is
//! one of the emitter: the declarations stay, and nothing is read before it is
//! written ([`validity`]).

use super::super::program::{
    BREAK, BREAKC, BREAKP, CALL, CALLNZ, DCL, DEF, DEFB, DEFI, ELSE, ENDIF, ENDLOOP, ENDREP, IF,
    IFC, LABEL, LOOP, PHASE, Program, REP, RET, SINCOS, TEXM3X2PAD, TEXM3X3PAD,
};

mod tests;
mod validity;

/// Opcodes that only make sense at their place in the flow.
const FLOW: [u32; 13] = [
    IF, IFC, ELSE, ENDIF, LOOP, ENDLOOP, REP, ENDREP, LABEL, RET, BREAK, BREAKC, BREAKP,
];

/// The smallest shader found that is valid and still fails, after `most` tries.
pub fn shrink(program: Program, most: usize, fails: impl Fn(&Program) -> bool) -> Program {
    let mut best = program;
    let mut left = most;
    loop {
        let before = best.instructions().len();
        // From the end, so that what reads a register goes before what writes it.
        for at in (0..before).rev() {
            for removed in smaller(&best, at) {
                let smaller = best.without(&removed);
                if !validity::is_valid(&smaller.parse()) {
                    continue;
                }
                if left == 0 {
                    return best;
                }
                left -= 1;
                if fails(&smaller) {
                    best = smaller;
                    break;
                }
            }
        }
        if best.instructions().len() == before {
            return best;
        }
    }
}

/// The sets of instructions to try without, the larger first.
fn smaller(program: &Program, at: usize) -> Vec<Vec<usize>> {
    let instructions = &program.instructions();
    let Some(&opcode) = instructions.get(at) else {
        return Vec::new();
    };
    let before = at.checked_sub(1).map(|before| instructions[before]);
    // The input a loop adds, and the last row of a matrix of model 1.
    let is_bound = matches!(before, Some(LOOP | REP | TEXM3X2PAD | TEXM3X3PAD));
    match opcode {
        DCL | PHASE => Vec::new(),
        // `sincos` of model 2 has to find its coefficients in two of them.
        DEF | DEFI | DEFB if instructions.contains(&SINCOS) => Vec::new(),
        IF | IFC | LOOP | REP => {
            let parts = parts(instructions, at);
            let last = *parts.last().expect("the opcode itself");
            let whole = (at..=last).collect();
            if is_bound {
                Vec::new()
            } else {
                vec![whole, parts]
            }
        }
        LABEL => {
            let body = instructions[at..].iter().position(|&opcode| opcode == RET);
            let Some(length) = body else {
                return Vec::new();
            };
            // The subroutine goes with every call of it.
            let label = program.first_number(at);
            let is_call = |&at: &usize| {
                matches!(instructions[at], CALL | CALLNZ) && program.first_number(at) == label
            };
            let calls = (0..instructions.len()).filter(is_call);
            vec![calls.chain(at..=at + length).collect()]
        }
        _ if is_bound => Vec::new(),
        TEXM3X2PAD => vec![vec![at, at + 1]],
        TEXM3X3PAD => vec![vec![at, at + 1, at + 2]],
        ELSE | BREAK | BREAKC | BREAKP => vec![vec![at]],
        opcode if FLOW.contains(&opcode) => Vec::new(),
        _ if program.is_second_of_pair(at + 1) => vec![vec![at, at + 1]],
        _ => vec![vec![at]],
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
