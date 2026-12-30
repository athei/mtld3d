//! The vertex stage of the fixed-function pipeline, built from the key of its render states.
//!
//! It transforms, lights and fogs a vertex and makes the texture
//! coordinates. Constants come as rows whose layout the state code decides,
//! and the stage ends as the programmable one does.

mod coordinates;
mod distance;
mod lighting;
mod transform;
mod vector;
mod vertex;

pub use vertex::lower as vertex;

#[cfg(test)]
mod tests;
