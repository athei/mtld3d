//! The stages of the fixed-function pipeline, built from the keys of its render states.
//!
//! The vertex stage transforms, lights and fogs a vertex and makes the
//! texture coordinates; the pixel stage runs the cascade of texture stages.
//! Constants come as rows whose layout the state code decides, and both
//! stages end as the programmable ones do.

mod coordinates;
mod distance;
mod lighting;
mod pixel;
mod stages;
mod transform;
mod vector;
mod vertex;

pub use pixel::lower as pixel;
pub use stages::limits_colors;
pub use vertex::lower as vertex;

#[cfg(test)]
#[cfg(target_os = "macos")]
mod tests;
