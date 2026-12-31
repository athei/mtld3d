//! The random branches, loops and calls around the other instructions.

use super::{
    super::super::program::{
        AL, BREAK, BREAKC, BREAKP, CALL, CALLNZ, ELSE, ENDIF, ENDLOOP, ENDREP, IF, IFC, LABEL,
        LOOP, MOV, MOVA, NOP, NOT, P0, Program, REP, RET, SETP, Src, VFACE, a, boolean, c, int,
        label, r, v,
    },
    CONSTANTS, Limits, Ports, Profile, SIGNED, SUBROUTINES, Writer,
};

impl Writer<'_> {
    /// The two sides of a comparison, in every lane or in one.
    pub fn compared(&mut self, is_scalar: bool) -> [Src; 2] {
        let mut ports = Ports::default();
        if self.profile == Profile::Ps3 && is_scalar && self.one_in(6) {
            // Only its sign counts.
            return [VFACE.read(), c(SIGNED).lane(0)];
        }
        [(); 2].map(|()| {
            if is_scalar {
                self.scalar(&mut ports)
            } else {
                self.vector(&mut ports)
            }
        })
    }

    /// One of the six comparisons, as the bits of an instruction.
    pub fn comparison(&mut self) -> u32 {
        (1 + self.index(6)) << 16
    }

    pub fn set_predicate(&mut self) {
        let opcode = SETP | self.comparison();
        let sources = self.compared(false);
        let mask = self.mask();
        self.op(opcode, P0.write(mask), &sources);
    }

    /// Set lanes of the address to small numbers from an input or a constant.
    pub fn set_address(&mut self) {
        let is_first_model = self.profile == Profile::Vs1;
        let lane = if is_first_model {
            [self.index(4); 4]
        } else {
            self.swizzle()
        };
        let source = if self.one_in(2) {
            let index = 1 + self.index(7);
            v(index).swizzle(lane)
        } else {
            c(self.index(CONSTANTS)).swizzle(lane)
        };
        if is_first_model {
            return self.op(MOV, a(0).write(0b0001), &[source]);
        }
        let mask = self.mask();
        self.maybe_predicated(MOVA, a(0).write(mask), &[source]);
    }

    pub fn static_condition(&mut self) -> Src {
        let condition = boolean(self.index(6)).read();
        if self.one_in(3) {
            condition.modifier(NOT)
        } else {
            condition
        }
    }

    pub fn lane_of_predicate(&mut self) -> Src {
        let lane = self.index(4);
        let predicate = P0.lane(lane);
        if self.one_in(2) {
            predicate.modifier(NOT)
        } else {
            predicate
        }
    }

    /// Statements that only some pixels may run.
    pub fn block(&mut self, count: usize, is_uniform: bool) {
        let before = (self.is_uniform, self.depth);
        self.is_uniform &= is_uniform;
        self.depth += 1;
        for _ in 0..count {
            self.statement();
        }
        (self.is_uniform, self.depth) = before;
    }

    pub fn branch(&mut self) {
        let kind = if self.profile.has_predicate() {
            self.random.below(3)
        } else {
            0
        };
        match kind {
            0 => {
                let condition = self.static_condition();
                self.bare(IF, &[condition]);
            }
            1 => {
                let opcode = IFC | self.comparison();
                let sources = self.compared(true);
                self.bare(opcode, &sources);
            }
            _ => {
                let condition = self.lane_of_predicate();
                self.bare(IF, &[condition]);
            }
        }
        let count = 1 + self.random.below(3);
        self.block(count, kind == 0);
        if self.one_in(2) {
            self.bare(ELSE, &[]);
            let count = 1 + self.random.below(3);
            self.block(count, kind == 0);
        }
        self.bare(ENDIF, &[]);
    }

    /// A loop with a constant count, with or without a counter.
    pub fn repeat(&mut self) {
        // ps_2_x has no counter.
        let is_counted = self.profile != Profile::Ps2X && self.one_in(2);
        let index = self.index(6);
        let count = int(index).read();
        if is_counted {
            self.bare(LOOP, &[AL.read(), count]);
        } else {
            self.bare(REP, &[count]);
        }
        let before = (self.loops, self.is_counted);
        self.loops += 1;
        // The counter of an outer loop is hidden only by another counter.
        self.is_counted |= is_counted;
        let can_break = self.profile.has_predicate() && self.one_in(2);
        let count = 1 + self.random.below(3);
        self.block(count, !can_break);
        if can_break {
            self.leave();
            let count = self.random.below(2);
            self.block(count, false);
        }
        (self.loops, self.is_counted) = before;
        self.bare(if is_counted { ENDLOOP } else { ENDREP }, &[]);
    }

    /// Leave the innermost loop in one of the three ways.
    pub fn leave(&mut self) {
        match self.random.below(3) {
            0 => {
                let opcode = BREAKC | self.comparison();
                let sources = self.compared(true);
                self.bare(opcode, &sources);
            }
            1 => {
                let condition = self.lane_of_predicate();
                self.bare(BREAKP, &[condition]);
            }
            _ => {
                let opcode = IFC | self.comparison();
                let sources = self.compared(true);
                self.bare(opcode, &sources);
                self.compute();
                self.bare(BREAK, &[]);
                self.bare(ENDIF, &[]);
            }
        }
    }

    pub fn call(&mut self) {
        let index = self.callable + self.random.below(SUBROUTINES - self.callable);
        self.called |= 1 << index;
        let target = label(u32::try_from(index).expect("a label")).read();
        match self.random.below(3) {
            0 => self.bare(CALL, &[target]),
            1 if self.profile.has_predicate() => {
                let condition = self.lane_of_predicate();
                self.bare(CALLNZ, &[target, condition]);
            }
            _ => {
                let condition = self.static_condition();
                self.bare(CALLNZ, &[target, condition]);
            }
        }
    }

    pub fn statement(&mut self) {
        let is_pixel = !self.profile.is_vertex();
        // Main code nests two loops and a subroutine one, three deep at most.
        // vs_2_0 has one loop deep, and no call in a subroutine.
        let is_main = self.callable == 0;
        let is_flat = self.profile == Profile::Vs2;
        let most_loops = match (is_main, is_flat) {
            (true, false) => 2,
            (false, true) => 0,
            _ => 1,
        };
        let has_flow = self.profile.has_flow() && self.limits.flow < Limits::FLOW;
        let can_call = has_flow && self.callable < SUBROUTINES && (is_main || !is_flat);
        match self.random.below(26) {
            0..2 if has_flow && self.depth < 3 => self.branch(),
            2..4 if has_flow && self.loops < most_loops => self.repeat(),
            4 if can_call && self.depth < 3 => self.call(),
            // A subroutine is short and seldom called, so a call in one needs a higher chance.
            14..18 if can_call && !is_main && self.depth < 3 => self.call(),
            5..8 if is_pixel || self.profile == Profile::Vs3 => self.sample(),
            8..10 if self.profile.has_predicate() => self.set_predicate(),
            10..12 if !is_pixel => self.set_address(),
            10..12 if self.profile != Profile::Ps2 => self.derive(),
            12 => self.bare(NOP, &[]),
            13 if is_pixel && self.can_kill && (self.depth > 0 || !self.profile.has_flow()) => {
                self.kill();
            }
            _ if self.has_slots() => self.compute(),
            _ => {}
        }
    }

    /// Give registers a first value.
    pub fn start_registers(&mut self, registers: &[u32]) {
        for &register in registers {
            let index = self.index(self.inputs());
            let input = self.input(index).swizzle(self.swizzle());
            self.op(MOV, r(register).all(), &[input]);
        }
    }

    /// The subroutines a call names, each a label, some statements and a return.
    pub fn subroutines(&mut self) -> Program {
        let mut all = self.profile.header();
        for index in 0..SUBROUTINES {
            if self.called & (1 << index) == 0 {
                continue;
            }
            let main = std::mem::replace(&mut self.program, self.profile.header());
            self.callable = index + 1;
            self.bare(
                LABEL,
                &[label(u32::try_from(index).expect("a label")).read()],
            );
            let count = 1 + self.random.below(3);
            self.block(count, false);
            self.bare(RET, &[]);
            all = all.append(&std::mem::replace(&mut self.program, main));
        }
        self.callable = 0;
        all
    }
}
