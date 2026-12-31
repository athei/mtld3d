//! The random instructions that compute.

use super::{
    super::super::program::{CMP, FRC, LRP, MAX, MIN, MOV, POW, SGE, SINCOS, SLT, Src, c, r},
    COMPUTING, CONSTANTS, DERIVED, Form, INFINITE, Ports, Profile, SERIES, Writer,
};

impl Writer<'_> {
    pub fn compute(&mut self) {
        let (opcode, form, stage) = self.pick(&COMPUTING);
        if !self.profile.has(opcode, stage) {
            return self.compute();
        }
        let mut ports = Ports::default();
        match form {
            Form::Lanes(count) => {
                let mut sources: Vec<_> = (0..count).map(|_| self.vector(&mut ports)).collect();
                // These pass infinity on or compare it, which D3D9 defines.
                let is_order = matches!(opcode, MIN | MAX | SLT | SGE | CMP);
                if is_order && ports.constants.is_empty() && !ports.relative && self.one_in(6) {
                    let lane = self.index(2);
                    sources[0] = c(INFINITE).lane(lane);
                }
                let target = self.target(&ports);
                // The destination of `lrp` is neither the first nor the last operand.
                let target = if opcode == LRP {
                    Self::free(target, &[sources[0], sources[2]])
                } else {
                    target
                };
                let mask = if opcode == FRC && self.profile == Profile::Vs1 {
                    // vs_1_1 has the fraction of the first two lanes only.
                    self.pick(&[0b0010, 0b0011])
                } else {
                    self.mask()
                };
                let dst = if opcode == FRC {
                    r(target).write(mask)
                } else {
                    self.destination(target, mask)
                };
                self.maybe_predicated(opcode, dst, &sources);
            }
            Form::Scalars(count) => {
                let sources: Vec<_> = (0..count).map(|_| self.scalar(&mut ports)).collect();
                let target = self.target(&ports);
                // The destination of `pow` is none of its operands.
                let target = if opcode == POW {
                    Self::free(target, &sources)
                } else {
                    target
                };
                let mask = self.mask();
                let dst = self.destination(target, mask);
                self.maybe_predicated(opcode, dst, &sources);
            }
            Form::Matrix(mask) => {
                // The rows take the port of the constants.
                ports.relative = true;
                let vector = self.vector(&mut ports);
                let rows = c(self.index(CONSTANTS - 4)).read();
                let target = self.target(&ports);
                let target = Self::free(target, &[vector]);
                self.maybe_predicated(opcode, r(target).write(mask), &[vector, rows]);
            }
            Form::Sum => {
                let sources = [
                    self.vector(&mut ports),
                    self.vector(&mut ports),
                    self.scalar(&mut ports),
                ];
                let target = self.target(&ports);
                let mask = self.mask();
                let dst = self.destination(target, mask);
                self.maybe_predicated(opcode, dst, &sources);
            }
            Form::Cross => {
                let sources = [(); 2].map(|()| self.register(&mut ports));
                let sources = sources.map(|source| self.modified(source, &mut ports));
                let target = self.target(&ports);
                let target = Self::free(target, &sources);
                let mask = 1 + self.index(7);
                let dst = self.destination(target, mask);
                self.maybe_predicated(opcode, dst, &sources);
            }
            Form::Length => {
                let source = self.vector(&mut ports);
                let target = self.target(&ports);
                let target = Self::free(target, &[source]);
                let mask = self.pick(&[0b0111, 0b1111]);
                let dst = self.destination(target, mask);
                self.maybe_predicated(opcode, dst, &[source]);
            }
            Form::Angle => self.angle(),
            Form::Sign => {
                let source = self.vector(&mut ports);
                let mask = self.mask();
                let target = self.index(4);
                // The last two operands are scratch registers, undefined afterwards,
                // and none of them is the first.
                let mut scratch = DERIVED.to_vec();
                scratch.retain(|&index| !source.reads(r(index)));
                scratch.truncate(2);
                let sources = [source, r(scratch[0]).read(), r(scratch[1]).read()];
                self.maybe_predicated(opcode, r(target).write(mask), &sources);
                self.start_registers(&scratch);
            }
        }
    }

    /// `target`, or a neighbour of it that is no operand.
    pub fn free(target: u32, sources: &[Src]) -> u32 {
        let class = if DERIVED.contains(&target) {
            DERIVED.to_vec()
        } else {
            vec![0, 1, 2, 3]
        };
        let is_free = |index: &u32| !sources.iter().any(|source| source.reads(r(*index)));
        let mut choices = std::iter::once(target).chain(class).chain(DERIVED);
        choices
            .find(is_free)
            .expect("fewer operands than registers")
    }

    /// `sincos` of an angle within half a turn.
    pub fn angle(&mut self) {
        let lane = self.index(4);
        // The constants and `frc` are within the range.
        let source = if self.one_in(2) {
            c(self.index(CONSTANTS)).lane(lane)
        } else {
            let source = self.index(4);
            self.op(FRC, r(source).write(1 << lane), &[r(source).lane(lane)]);
            r(source).lane(lane)
        };
        let target = self.index(4);
        let target = Self::free(target, &[source]);
        let mask = self.pick(&[0b01, 0b10, 0b11]);
        let mut sources = vec![source];
        let dst = r(target).write(mask);
        if self.profile.is_model_3() {
            self.maybe_predicated(SINCOS, dst, &sources);
        } else {
            sources.extend([c(SERIES).read(), c(SERIES + 1).read()]);
            self.op(SINCOS, dst, &sources);
            // Model 2 leaves the first three lanes undefined that it does not write.
            let input = self.index(self.inputs());
            let input = self.input(input).read();
            self.op(MOV, r(target).write(0b0111 & !mask), &[input]);
        }
    }
}
