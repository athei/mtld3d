//! What the instructions of a random shader read and write.

use super::{
    super::super::program::{Dst, Reg, Src, a, c, r, v},
    CONSTANTS, DERIVED, PLAIN_SWIZZLES, Ports, Profile, RELATIVE, SIGNED, TEMPS, Writer,
};

impl Writer<'_> {
    /// A register to read: a temporary, a constant or an input, maybe a relative one.
    pub fn register(&mut self, ports: &mut Ports) -> Src {
        // An index of an input or a constant within the loop or by address.
        let has_address = self.profile.is_vertex();
        match self.random.below(12) {
            0..5 => {
                let index = self.index(TEMPS);
                ports.derived |= DERIVED.contains(&index);
                r(index).read()
            }
            5..9 => {
                // Before model 3 two operands may name the one constant.
                let is_full = ports.constants.len() == 2 && !self.profile.is_model_3();
                if ports.relative || is_full {
                    return r(self.index(4)).read();
                }
                if let Some(&index) = ports.constants.first() {
                    ports.constants.push(index);
                    return c(index).read();
                }
                if has_address && self.one_in(3) {
                    ports.relative = true;
                    let base = u32::try_from(RELATIVE + self.random.below(12)).expect("a constant");
                    return if self.profile == Profile::Vs1 {
                        c(base).relative_in_model_1()
                    } else if self.is_counted && self.one_in(2) {
                        c(base).relative_to_counter()
                    } else {
                        let lane = self.index(4);
                        c(base).relative(a(0), lane)
                    };
                }
                let index = if self.one_in(8) {
                    SIGNED
                } else {
                    self.index(CONSTANTS)
                };
                ports.constants.push(index);
                c(index).read()
            }
            _ => {
                if self.is_counted
                    && self.profile.is_model_3()
                    && ports.inputs.is_empty()
                    && self.one_in(2)
                {
                    // The counter ends below the eight inputs.
                    ports.inputs.push(0);
                    ports.relative_input = true;
                    return v(0).relative_to_counter();
                }
                if ports.relative_input {
                    return r(self.index(4)).read();
                }
                let index = ports.inputs.first().copied();
                let index = index.unwrap_or_else(|| self.index(self.inputs()));
                ports.inputs = vec![index];
                self.input(index).read()
            }
        }
    }

    /// The inputs a shader declares.
    pub const fn inputs(&self) -> usize {
        match self.profile {
            Profile::Ps2 | Profile::Ps2X => 6,
            _ => 8,
        }
    }

    pub const fn input(&self, index: u32) -> Reg {
        match self.profile {
            // Two colours and texture coordinates.
            Profile::Ps2 | Profile::Ps2X if index >= 2 => a(index - 2),
            _ => v(index),
        }
    }

    pub fn swizzle(&mut self) -> [u32; 4] {
        if self.profile == Profile::Ps2 || self.one_in(3) {
            return if self.one_in(2) {
                [self.index(4); 4]
            } else {
                self.pick(&PLAIN_SWIZZLES)
            };
        }
        [(); 4].map(|()| self.index(4))
    }

    /// A sign, and in model 3 an absolute value.
    pub fn modified(&mut self, source: Src, ports: &mut Ports) -> Src {
        const ABSOLUTE: u32 = 11;
        const NEGATED_ABSOLUTE: u32 = 12;
        let (is_negated, mut is_absolute) = match self.random.below(10) {
            0..3 => (true, false),
            3 => (false, true),
            4 => (true, true),
            _ => (false, false),
        };
        is_absolute &= self.profile.is_model_3();
        if source.is_constant() {
            is_absolute = *ports.absolute.get_or_insert(is_absolute);
        }
        match (is_negated, is_absolute) {
            (false, false) => source,
            (true, false) => source.negated(),
            (false, true) => source.modifier(ABSOLUTE),
            (true, true) => source.modifier(NEGATED_ABSOLUTE),
        }
    }

    pub fn vector(&mut self, ports: &mut Ports) -> Src {
        let swizzle = self.swizzle();
        let source = self.register(ports).swizzled(swizzle);
        self.modified(source, ports)
    }

    pub fn scalar(&mut self, ports: &mut Ports) -> Src {
        let lane = self.index(4);
        let source = self.register(ports).swizzled([lane; 4]);
        self.modified(source, ports)
    }

    /// A temporary to write, one of the derived ones if an operand is.
    pub fn target(&mut self, ports: &Ports) -> u32 {
        if ports.derived {
            self.pick(&DERIVED)
        } else {
            self.index(TEMPS)
        }
    }

    pub fn mask(&mut self) -> u32 {
        if self.one_in(2) {
            0b1111
        } else {
            1 + self.index(15)
        }
    }

    /// The destination of a computation, sometimes limited to zero to one.
    pub fn destination(&mut self, target: u32, mask: u32) -> Dst {
        let dst = r(target).write(mask);
        // Vertex shaders have the modifier from model 3 on.
        let has_limit = !matches!(self.profile, Profile::Vs1 | Profile::Vs2);
        let is_saturated = has_limit && self.one_in(6);
        let dst = if is_saturated { dst.saturate() } else { dst };
        // The hint asks for less, so a result of full precision is right.
        if !self.profile.is_vertex() && self.one_in(6) {
            dst.partial()
        } else {
            dst
        }
    }
}
