//! Holds the fixed-function pipeline against an interpreter of the states it is set up with.
//!
//! [`vertex`] and [`pixel`] compute what D3D9 defines from the states an
//! application sets, and share the numbers, the samples, the fog, the alpha
//! test and the sRGB encoding with the shaders. [`draws`] hands the same
//! states to the renderer, which makes the keys and the constants of them, so
//! a wrong key fails as a wrong shader does. [`random`] picks the states.

mod draws;
mod pixel;
mod random;
mod vertex;
