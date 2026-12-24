//! `gpu-probe`: whether a fresh process gets one GPU copy done.
//!
//! A stall record runs it beside the silent process (see `stall`). It loads
//! nothing of the layer, so a probe that does not finish means that the GPU
//! serves no process of the machine, and one that finishes puts the stall in
//! the processes that hang. Every step prints a line once it is done, so the
//! last line of a probe that was stopped names the step before the one it
//! hangs in. It sets no limit of its own: the caller stops it.

use std::{process::ExitCode, time::Instant};

use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions,
};

/// The first argument that selects the probe.
pub const PROBE: &str = "gpu-probe";

/// Bytes the probe has the GPU copy.
const COPIED: usize = 4096;

// MTLCreateSystemDefaultDevice requires CoreGraphics to be linked.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

/// Create a device and have it copy one buffer into another.
///
/// # Errors
///
/// Returns the object Metal did not create, or the status of a command
/// buffer that did not complete.
pub fn main() -> Result<ExitCode, String> {
    let started = Instant::now();
    let step = |done: &str| println!("gpu-probe: {done} after {:?}", started.elapsed());
    let missing = |what: &str| format!("gpu-probe: no {what}");
    step("started");
    let device = MTLCreateSystemDefaultDevice().ok_or_else(|| missing("device"))?;
    step("device created");
    let queue = device
        .newCommandQueue()
        .ok_or_else(|| missing("command queue"))?;
    let new_buffer = || {
        device
            .newBufferWithLength_options(COPIED, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| missing("buffer"))
    };
    let (from, to) = (new_buffer()?, new_buffer()?);
    let commands = queue
        .commandBuffer()
        .ok_or_else(|| missing("command buffer"))?;
    let blit = commands
        .blitCommandEncoder()
        .ok_or_else(|| missing("blit encoder"))?;
    // SAFETY: both buffers are COPIED bytes long, and the command buffer
    // retains them until it has completed.
    unsafe {
        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&from, 0, &to, 0, COPIED);
    }
    blit.endEncoding();
    commands.commit();
    step("copy committed");
    commands.waitUntilCompleted();
    let status = commands.status();
    if status != MTLCommandBufferStatus::Completed {
        return Err(format!("gpu-probe: the copy ended with {status:?}"));
    }
    step("copy completed");
    Ok(ExitCode::SUCCESS)
}
