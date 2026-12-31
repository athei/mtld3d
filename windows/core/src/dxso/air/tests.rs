//! Tests of the shaders AIR makes, and what they share.
//!
//! The devices are behind one interface (`scene`): Metal on macOS, where AIR
//! draws, and Microsoft's D3D9 on Windows, which draws the bytecode itself. The
//! modules that need Metal, or say what it does, are for macOS alone.

#[cfg(target_os = "macos")]
mod apple;
#[cfg(target_os = "macos")]
pub mod differences;
pub mod disassembly;
pub mod image;
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(target_os = "macos")]
mod modules;
pub mod program;
mod reader;
pub mod reference;
pub mod scene;
#[cfg(target_os = "macos")]
pub mod values;
pub mod workarounds;
