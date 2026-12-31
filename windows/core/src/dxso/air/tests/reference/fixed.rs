//! Holds the fixed-function pipeline against an interpreter of the states it is set up with.
//!
//! [`vertex`] and [`pixel`] compute what D3D9 defines from the states an
//! application sets, and share the numbers, the samples, the fog, the alpha
//! test and the sRGB encoding with the shaders. [`calls`] makes the calls of
//! an application of the same states. On macOS the renderer gets them, which
//! makes the keys and the constants of them, so a wrong key fails as a wrong
//! shader does. On Windows the devices of Microsoft get them. [`random`] picks
//! the states.

pub mod calls;
mod draws;
mod pixel;
mod random;
#[cfg(windows)]
#[path = "fixed/direct3d.rs"]
mod stages;
#[cfg(target_os = "macos")]
#[path = "fixed/metal.rs"]
mod stages;
mod vertex;
