//! A named colour space for Steam's overlay to read off the metal layer.
//!
//! Steam loads `gameoverlayrenderer.dylib` into a game it starts. At each
//! commit that presents a drawable, the overlay reads the `colorspace` of a
//! layer with extended dynamic range and passes the name
//! `CGColorSpaceCopyName` gives to `CFStringHasSuffix`, looking for `_PQ`,
//! without a check for null. A colour space made from a display's own profile
//! has no name, and the HDR layer carries one by default
//! (`apply_hdr_colorspace_passthrough`), so the read crashes the presenting
//! thread.
//!
//! While that library is loaded, the layer's `colorspace` getter therefore
//! answers with a named extended-linear space whenever the layer's own space
//! has no name. The layer keeps its own space, which is what is composited:
//! the setter and Core Animation use the layer's storage, and the one place
//! in `CAMetalLayer` that calls the getter (`setPixelFormat:`) only asks
//! whether there is a space at all, which the answer never changes. Code here
//! that wants the layer's own space reads it with [`real_colorspace`].
//!
//! The getter reaches a layer in one of two ways ([`answer_with_a_name`]). A
//! plain `CAMetalLayer` becomes a [`NamedColorspaceLayer`], alone. A layer of
//! any other class keeps it, and the class gets the getter, which changes the
//! answer of every instance of that class in the process: of every Wine metal
//! view for a `WineMetalLayer`, on a Wine whose `nextDrawable` override has
//! to stay, and of every observed plain `CAMetalLayer` for the subclass a
//! key-value observer made, which a change of class would remove.
//!
//! The library arrives before the first layer or after it. Steam asks dyld to
//! insert it at launch. A Wine loader signed so that dyld ignores that
//! request gets it by `dlopen` instead, when the game first brings up the
//! Steam client, which can be while a device presents, and the overlay's
//! hooks are then installed around the layer that exists. dyld's add-image
//! callback reports both: the images loaded already when it is registered,
//! and a later one before its initializers run, so before it can hook a
//! commit. A library with Objective-C classes is never unloaded, so nothing
//! undoes the change.

use core::{
    ffi::{CStr, c_char, c_void},
    ptr::NonNull,
    sync::atomic::{AtomicBool, Ordering},
};
use std::sync::{LazyLock, Once};

use log::info;
use objc2::{
    ClassType, define_class,
    runtime::{AnyClass, AnyObject, Imp, Method, Sel},
};
use objc2_core_foundation::CFRetained;
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceExtendedLinearDisplayP3};
use objc2_quartz_core::CAMetalLayer;

use super::attachment;
use crate::LOG_TARGET;

/// The file name of the library Steam loads into a game.
const OVERLAY_LIBRARY: &[u8] = b"gameoverlayrenderer.dylib";

/// The selector of the getter the overlay calls.
const COLORSPACE: &CStr = c"colorspace";

/// The overlay's library is loaded.
///
/// A static because the fact is one of the process, written by dyld's
/// callback, which has no object to reach. It is set once and never cleared.
static OVERLAY_LOADED: AtomicBool = AtomicBool::new(false);

/// The type of `CAMetalLayer`'s `colorspace` getter, which returns a borrowed reference.
type ColorspaceGetter = unsafe extern "C-unwind" fn(&CAMetalLayer, Sel) -> *const CGColorSpace;

unsafe extern "C" {
    /// dyld's registration of a callback for every image, loaded already or later.
    ///
    /// The `libc` crate has the other image calls of `<mach-o/dyld.h>` and
    /// not this one.
    fn _dyld_register_func_for_add_image(added: extern "C" fn(*const c_void, isize));
}

define_class!(
    /// The `CAMetalLayer` a plain layer becomes while the overlay is loaded.
    ///
    /// It adds no instance variables, so a layer changes into it in place, and
    /// is a plain `CAMetalLayer` in everything but its getter.
    #[unsafe(super(CAMetalLayer))]
    #[name = "Mtld3dNamedColorspaceLayer"]
    pub struct NamedColorspaceLayer;

    impl NamedColorspaceLayer {
        #[unsafe(method(colorspace))]
        fn named_colorspace(&self) -> *const CGColorSpace {
            named_answer(self)
        }
    }
);

/// What [`answer_with_a_name`] did to a layer.
#[derive(Debug, PartialEq, Eq)]
pub enum Answer {
    /// The layer's getter answered with a name before the call.
    Present,
    /// The plain layer is a [`NamedColorspaceLayer`] now.
    Subclassed,
    /// The layer keeps its class, which has the getter now, for all its instances.
    AddedToClass,
    /// The layer's class has a getter of its own, which stays.
    Refused,
}

/// Give `layer` the named answer if the overlay is loaded, now or later. **Main thread only.**
///
/// Attach calls it once the layer's record is registered. The first call
/// starts the watch for the library, and dyld reports the images already
/// loaded before that call returns. A library reported on another thread at
/// this moment is not missed: the callback sets the flag before it walks the
/// records, and this reads the flag after the record went in.
pub fn cover_layer(layer: &CAMetalLayer) {
    /// The watch is installed.
    ///
    /// The resource is process-wide: dyld's list of images, which takes a
    /// callback for good.
    static WATCHING: Once = Once::new();
    WATCHING.call_once(|| {
        // Registered with the runtime here, so the callback, which runs under
        // dyld's lock, finds the class made.
        let _ = NamedColorspaceLayer::class();
        // SAFETY: the callback has the signature dyld calls, and dyld drops
        // it should the image it lives in ever be unloaded.
        unsafe { _dyld_register_func_for_add_image(image_added) };
    });
    if OVERLAY_LOADED.load(Ordering::Acquire) {
        answer_with_a_name(layer);
    }
}

/// Have `layer`'s getter answer with a name where its own space has none.
///
/// Safe on any thread: the runtime takes a change of an object's class or of
/// a class's methods while other threads send the object messages. A
/// key-value observer that subclasses the layer in the same instant on
/// another thread would be undone; no code here observes a layer.
pub fn answer_with_a_name(layer: &CAMetalLayer) -> Answer {
    let object: &AnyObject = layer.as_ref();
    let class = object.class();
    let getter = getter_of(NamedColorspaceLayer::class(), Sel::register(COLORSPACE));
    if has_getter(class, getter) {
        return Answer::Present;
    }
    let answer = if class == CAMetalLayer::class() {
        // SAFETY: the object's class is exactly `CAMetalLayer`, and the
        // subclass adds no instance variables, so the object is laid out as
        // one and only the lookup of the getter changes.
        unsafe { AnyObject::set_class(object, NamedColorspaceLayer::class()) };
        Answer::Subclassed
    } else if add_getter(class, getter) {
        Answer::AddedToClass
    } else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "present: the metal layer's class {:?} has a colorspace getter of its own → kept; \
             Steam's overlay crashes on it if the colour space has no name",
            class.name(),
        );
        return Answer::Refused;
    };
    info!(
        target: LOG_TARGET,
        "present: layer {:#x} of class {:?} answers Steam's overlay with a named colour space \
         ({answer:?})",
        core::ptr::from_ref(layer) as usize,
        class.name(),
    );
    answer
}

/// The colour space `layer` carries, past the answer the overlay gets.
pub fn real_colorspace(layer: &CAMetalLayer) -> Option<CFRetained<CGColorSpace>> {
    let space = NonNull::new(own_colorspace(layer).cast_mut())?;
    // SAFETY: the layer owns the space its getter returned, and the retain
    // taken here keeps it for the caller.
    Some(unsafe { CFRetained::retain(space) })
}

/// dyld's callback for an image: note the overlay, and cover the layers that exist.
///
/// Runs on the thread that loads the image, under dyld's lock, before the
/// image's initializers. A hop to the main thread could wait for a thread
/// that waits for that lock, and one that is not waited for would let the
/// overlay hook a commit first, so the layers are changed here.
extern "C" fn image_added(header: *const c_void, _slide: isize) {
    if !is_overlay_image(header) {
        return;
    }
    OVERLAY_LOADED.store(true, Ordering::Release);
    info!(
        target: LOG_TARGET,
        "present: Steam's overlay is loaded; a metal layer whose colour space has no name answers \
         it with a named one",
    );
    for layer in attachment::retain_live_layers() {
        answer_with_a_name(&layer);
    }
}

/// Whether the image at `header` is the overlay's library, by its file name.
fn is_overlay_image(header: *const c_void) -> bool {
    // SAFETY: zeroed `Dl_info` is a valid out-param for `dladdr`.
    let mut found: libc::Dl_info = unsafe { core::mem::zeroed() };
    // SAFETY: `dladdr` reads the address only as an opaque value and fills `found`.
    if unsafe { libc::dladdr(header, &raw mut found) } == 0 || found.dli_fname.is_null() {
        return false;
    }
    let path: *const c_char = found.dli_fname;
    // SAFETY: dyld's NUL-terminated path of an image that is loaded, valid
    // while the image is, which is until after this callback.
    names_the_overlay(unsafe { CStr::from_ptr(path) }.to_bytes())
}

/// Whether the file name of the image path `path` is the overlay library's.
fn names_the_overlay(path: &[u8]) -> bool {
    path.rsplit(|&byte| byte == b'/').next() == Some(OVERLAY_LIBRARY)
}

/// Add `getter` to `class`, a subclass of `CAMetalLayer`; `false` when it defines its own.
///
/// An attach and dyld's callback can add it at once. The runtime takes one of
/// the two and refuses the other, whose class then has the getter all the same.
fn add_getter(class: &AnyClass, getter: &Method) -> bool {
    // SAFETY: `getter` is a method of a registered class, which the runtime
    // keeps for the life of the process.
    let types = unsafe { objc2::ffi::method_getTypeEncoding(getter) };
    // SAFETY: `class` is a registered subclass of `CAMetalLayer`, whose getter
    // has the same signature. The implementation uses its receiver only as a
    // `CAMetalLayer`. The runtime locks the class for the change.
    let added = unsafe {
        objc2::ffi::class_addMethod(
            core::ptr::from_ref(class).cast_mut(),
            getter.name(),
            getter.implementation(),
            types,
        )
    }
    .as_bool();
    added || has_getter(class, getter)
}

/// Whether instances of `class`, a `CAMetalLayer` or a subclass, answer with `getter`.
fn has_getter(class: &AnyClass, getter: &Method) -> bool {
    core::ptr::fn_addr_eq(
        getter_of(class, getter.name()).implementation(),
        getter.implementation(),
    )
}

/// The `colorspace` method instances of `class`, a `CAMetalLayer` or a subclass, answer with.
fn getter_of(class: &AnyClass, selector: Sel) -> &Method {
    class
        .instance_method(selector)
        .expect("CAMetalLayer declares colorspace")
}

/// The colour space `layer` stores, borrowed from it, null for none.
///
/// `CAMetalLayer`'s own getter, whatever class the layer has.
fn own_colorspace(layer: &CAMetalLayer) -> *const CGColorSpace {
    let selector = Sel::register(COLORSPACE);
    let implementation = getter_of(CAMetalLayer::class(), selector).implementation();
    // SAFETY: `CAMetalLayer.colorspace` is declared `CGColorSpaceRef` with no
    // arguments, the type `ColorspaceGetter` spells with the receiver and the
    // selector every method takes.
    let getter = unsafe { core::mem::transmute::<Imp, ColorspaceGetter>(implementation) };
    // SAFETY: `layer` is a `CAMetalLayer`, and the selector is the one the
    // implementation was looked up by.
    unsafe { getter(layer, selector) }
}

/// What `layer`'s getter answers: its own space, or a named one when that has no name.
fn named_answer(layer: &CAMetalLayer) -> *const CGColorSpace {
    /// The named space, as the address of a reference that is never released.
    ///
    /// The resource is process-wide: Core Graphics keeps one space per name.
    /// An address because `CGColorSpace` is not marked `Sync`; the object is
    /// immutable. `0` when Core Graphics has no such space.
    static NAMED: LazyLock<usize> = LazyLock::new(|| {
        // SAFETY: a CoreGraphics string constant, valid for the process lifetime.
        let name = unsafe { kCGColorSpaceExtendedLinearDisplayP3 };
        let Some(space) = CGColorSpace::with_name(Some(name)) else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "present: CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearDisplayP3) \
                 returned nil → Steam's overlay reads the layer's own colour space",
            );
            return 0;
        };
        CFRetained::into_raw(space).as_ptr() as usize
    });

    let own = own_colorspace(layer);
    // SAFETY: the space is null or the one the layer held when it was read.
    // The reference is borrowed: `follow_screen_layer_mode` can set another
    // space on the main thread while the overlay's thread is in here, and the
    // layer then releases this one. Every caller of the borrowed getter, the
    // overlay with `CAMetalLayer`'s own included, has that same race.
    let Some(space) = (unsafe { own.as_ref() }) else {
        return own;
    };
    if CGColorSpace::name(Some(space)).is_some() || *NAMED == 0 {
        return own;
    }
    *NAMED as *const CGColorSpace
}

#[cfg(test)]
mod tests;
