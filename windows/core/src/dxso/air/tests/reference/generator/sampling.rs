//! The random samples, derivatives and pixels that end.

use super::{
    super::super::program::{
        BIASED, DSX, DSY, MOV, PROJECTED, Src, TEXKILL, TEXLD, TEXLDD, TEXLDL, c, r, s,
    },
    DERIVED, POSITIVE, Ports, Profile, SLOTS, TEMPS, Writer,
};

impl Writer<'_> {
    /// A place to sample: an input, or a register no derivative reaches.
    ///
    /// It has no modifier, and the operands of a sample name one input.
    pub fn coordinate(&mut self, needs_input: bool, ports: &mut Ports) -> Src {
        let register = if needs_input || self.one_in(2) {
            // The first two inputs of model 2 are colours.
            let first = if self.profile.is_model_3() { 0 } else { 2 };
            let index = first + self.random.below(self.inputs() - first);
            let index = u32::try_from(index).expect("an input");
            let index = *ports.inputs.first().unwrap_or(&index);
            ports.inputs = vec![index];
            self.input(index)
        } else {
            r(self.index(4))
        };
        if self.profile.is_model_3() {
            register.swizzle(self.swizzle())
        } else {
            register.read()
        }
    }

    pub fn sample(&mut self) {
        let sampler = s(self.index(SLOTS));
        let is_model_3 = self.profile.is_model_3();
        let sampler = if is_model_3 && self.one_in(2) {
            sampler.swizzle(self.swizzle())
        } else {
            sampler.read()
        };
        let mut ports = Ports::default();
        let is_predicated = self.takes_predicate();
        // A register other pixels may not have needs a sample without derivatives.
        let needs_input = !self.is_uniform || is_predicated;
        let is_vertex = self.profile.is_vertex();
        let target = self.index(TEMPS);
        let mask = if is_model_3 { self.mask() } else { 0b1111 };
        let dst = r(target).write(mask);
        match self.random.below(6) {
            0..2 if is_model_3 => {
                let place = self.coordinate(false, &mut ports);
                self.instruction(is_predicated, TEXLDL, dst, &[place, sampler]);
            }
            _ if is_vertex => {
                let place = self.coordinate(false, &mut ports);
                self.instruction(is_predicated, TEXLDL, dst, &[place, sampler]);
            }
            2..4 if self.profile != Profile::Ps2 => {
                let place = self.coordinate(false, &mut ports);
                let gradients = [(); 2].map(|()| self.coordinate(false, &mut ports));
                let sources = [place, sampler, gradients[0], gradients[1]];
                self.instruction(is_predicated, TEXLDD, dst, &sources);
            }
            form => {
                let place = self.coordinate(needs_input, &mut ports);
                let control = [0, PROJECTED, BIASED][form % 3];
                if !self.has_room_for(dst, &[place]) {
                    return;
                }
                self.instruction(is_predicated, TEXLD | control, dst, &[place, sampler]);
            }
        }
    }

    pub fn derive(&mut self) {
        let opcode = self.pick(&[DSX, DSY]);
        let is_predicated = self.takes_predicate();
        let is_uniform = self.is_uniform && !is_predicated;
        let source = if is_uniform && self.one_in(2) {
            let index = self.index(4);
            r(index).swizzle(self.swizzle())
        } else {
            let index = self.index(self.inputs());
            self.input(index).swizzle(self.swizzle())
        };
        let target = self.pick(&DERIVED);
        let mask = self.mask();
        self.instruction(is_predicated, opcode, r(target).write(mask), &[source]);
    }

    /// End some pixels by one lane that changes over the target.
    pub fn kill(&mut self) {
        self.can_kill = false;
        let lane = self.index(4);
        let bit = 1 << lane;
        let index = self.index(self.inputs());
        let input = self.input(index);
        // A colour of model 2 is no operand of `texkill`.
        let is_operand = index >= 2 || self.profile.is_model_3();
        // Before model 3 every lane counts.
        let is_model_3 = self.profile.is_model_3();
        let tested = if is_operand && self.one_in(3) {
            input.write(if is_model_3 { bit } else { 0b1111 })
        } else {
            let tested = r(self.index(4));
            if !self.has_room_for(tested.all(), &[]) {
                return;
            }
            self.op(MOV, tested.all(), &[c(POSITIVE).read()]);
            self.op(MOV, tested.write(bit), &[input.lane(lane)]);
            let mask = self.mask() | bit;
            tested.write(if is_model_3 { mask } else { 0b1111 })
        };
        self.maybe_predicated(TEXKILL, tested, &[]);
    }
}
