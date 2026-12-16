//! Whether the window server composites a window's layer, or the display scans it out itself.
//!
//! macOS has no public word on it. `CoreAnimation` answers it through the
//! private `-[CAMetalLayer displayCompositingInternalStatus]`: 0 while the
//! layer goes to the display directly, non-zero while the window server
//! draws it into the screen first, which takes the frame a refresh or more
//! longer, and all ones while the screen is locked. The Metal HUD's
//! Direct/Composited row reads the same. The present pacer follows the
//! answer to take that latency off again the moment the compositor lets go;
//! on a macOS without the method, the pacer tries for itself.

use objc2::{
    Encode, extern_class, extern_methods,
    runtime::{NSObject, NSObjectProtocol, Sel},
};
use objc2_quartz_core::CAMetalLayer;

use super::pacing::Compositing;

/// What every layer reads while the screen is locked: it says nothing of the window.
const LOCKED: u64 = u64::MAX;

extern_class!(
    /// `CAMetalLayer`, declared again to carry the status method its headers leave out.
    ///
    /// The same Objective-C class as `objc2_quartz_core::CAMetalLayer`; a layer
    /// is downcast to it, a checked cast, before the method is called.
    #[unsafe(super(NSObject))]
    #[name = "CAMetalLayer"]
    struct StatusLayer;
);

impl StatusLayer {
    extern_methods!(
        /// 0 while the layer goes to the display directly, non-zero while composited.
        ///
        /// # Safety
        ///
        /// The layer answers `displayCompositingInternalStatus` with an
        /// unsigned 64-bit integer ([`answers_status`]).
        #[unsafe(method(displayCompositingInternalStatus))]
        #[unsafe(method_family = none)]
        unsafe fn display_compositing_internal_status(&self) -> u64;
    );
}

/// Whether `layer` answers the status method as declared: no argument, and a `u64` back.
///
/// The workspace turns objc2's own check of each call off, for generated
/// bindings; a method declared by hand is checked here instead, so a macOS
/// that changed its type is read as no answer rather than misread.
fn answers_status(layer: &StatusLayer) -> bool {
    let sel = Sel::register(c"displayCompositingInternalStatus");
    if !layer.respondsToSelector(sel) {
        return false;
    }
    layer.class().instance_method(sel).is_some_and(|method| {
        method.arguments_count() == 2
            && method
                .return_type()
                .to_str()
                .is_ok_and(|ret| u64::ENCODING.equivalent_to_str(ret))
    })
}

/// How the window server shows `layer` now. **Main thread only.**
pub fn read(layer: &CAMetalLayer) -> Compositing {
    let layer: &NSObject = layer;
    let status_layer = layer.downcast_ref::<StatusLayer>();
    let Some(status_layer) = status_layer.filter(|l| answers_status(l)) else {
        mtld3d_shared::log_once_warn!(
            target: crate::LOG_TARGET,
            "present: CAMetalLayer has no displayCompositingInternalStatus returning a u64 on \
             this macOS; the pacer tries for itself whether the compositor still holds the \
             window"
        );
        return Compositing::Unknown;
    };
    // SAFETY: the layer answers the selector with a u64, checked above.
    let status = unsafe { status_layer.display_compositing_internal_status() };
    match status {
        0 => Compositing::Direct,
        LOCKED => Compositing::Unknown,
        _ => Compositing::Composited,
    }
}
