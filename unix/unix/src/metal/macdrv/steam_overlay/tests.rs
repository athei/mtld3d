//! Unit tests for the named colour space Steam's overlay reads off the layer.
//!
//! The getter is pinned on real layers: a plain one, one under a key-value
//! observer, one of a subclass in the role of `WineMetalLayer`, and one of a
//! subclass with a getter of its own. The library is pinned with a stand-in
//! built from `tests/gameoverlayrenderer.c`, which reads a layer the way the
//! overlay's commit hook does and crashes on a colour space without a name.
//! Each of those tests runs in a process of its own, with the stand-in
//! inserted at launch or loaded after the layer exists.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use libloading::{Library, Symbol};
use mtld3d_shared::mtl::ColorSpacePolicy;
use objc2::{extern_methods, rc::Retained, runtime::NSObject};
use objc2_core_graphics::{kCGColorSpaceAdobeRGB1998, kCGColorSpaceExtendedLinearSRGB};
use objc2_foundation::{
    NSKeyValueObservingOptions, NSObjectNSKeyValueObserverRegistration, NSString,
};

use super::*;

/// Names the stand-in library for the child process that loads it late.
const LIBRARY_VARIABLE: &str = "MTLD3D_TEST_OVERLAY_LIBRARY";

/// Names the layer the stand-in's constructor reads, as a hexadecimal address.
const LAYER_VARIABLE: &str = "MTLD3D_TEST_OVERLAY_LAYER";

define_class!(
    /// A layer subclass without a getter of its own, as `WineMetalLayer` is.
    #[unsafe(super(CAMetalLayer))]
    #[name = "Mtld3dTestOverlayHookLayer"]
    struct HookLayer;
);

define_class!(
    /// A layer subclass that has a `colorspace` getter already.
    #[unsafe(super(CAMetalLayer))]
    #[name = "Mtld3dTestOverlayGetterLayer"]
    struct GetterLayer;

    impl GetterLayer {
        #[unsafe(method(colorspace))]
        fn colorspace_of_its_own(&self) -> *const CGColorSpace {
            core::ptr::null()
        }
    }
);

define_class!(
    /// A key-value observer that is never told anything.
    #[unsafe(super(NSObject))]
    #[name = "Mtld3dTestOverlayObserver"]
    struct Observer;
);

impl HookLayer {
    extern_methods!(
        #[unsafe(method(new))]
        #[unsafe(method_family = new)]
        fn new() -> Retained<Self>;
    );
}

impl GetterLayer {
    extern_methods!(
        #[unsafe(method(new))]
        #[unsafe(method_family = new)]
        fn new() -> Retained<Self>;
    );
}

impl Observer {
    extern_methods!(
        #[unsafe(method(new))]
        #[unsafe(method_family = new)]
        fn new() -> Retained<Self>;
    );
}

/// An extended-linear colour space without a name, as a display's own profile gives.
fn space_without_a_name() -> CFRetained<CGColorSpace> {
    // SAFETY: a CoreGraphics string constant, valid for the process lifetime.
    let base = unsafe { kCGColorSpaceAdobeRGB1998 };
    let space = CGColorSpace::with_name(Some(base))
        .and_then(|base| base.extended_linearized())
        .expect("Core Graphics linearizes Adobe RGB");
    assert!(
        CGColorSpace::name(Some(&space)).is_none(),
        "the premise: Core Graphics names no extended-linear Adobe RGB"
    );
    space
}

/// Configure `layer` as the HDR layer is, tagged with `space`.
fn tag_hdr(layer: &CAMetalLayer, space: &CGColorSpace) {
    layer.setColorspace(Some(space));
    layer.setWantsExtendedDynamicRangeContent(true);
}

/// The name of the colour space `layer`'s getter answers with.
fn answered_name(layer: &CAMetalLayer) -> Option<String> {
    CGColorSpace::name(layer.colorspace().as_deref()).map(|name| name.to_string())
}

/// The isa class of `layer`, which a key-value observer's subclass replaces.
fn class_of(layer: &CAMetalLayer) -> &'static AnyClass {
    let object: &AnyObject = layer.as_ref();
    object.class()
}

#[test]
fn a_plain_layer_answers_with_a_name_and_keeps_its_space() {
    let layer = CAMetalLayer::new();
    let space = space_without_a_name();
    tag_hdr(&layer, &space);
    assert_eq!(answered_name(&layer), None, "what the overlay crashes on");

    assert_eq!(answer_with_a_name(&layer), Answer::Subclassed);
    assert_eq!(class_of(&layer), NamedColorspaceLayer::class());
    assert_eq!(
        answered_name(&layer).as_deref(),
        Some("kCGColorSpaceExtendedLinearDisplayP3")
    );
    assert_eq!(
        real_colorspace(&layer).as_deref(),
        Some(&*space),
        "the layer keeps the space it was given"
    );
    assert_eq!(
        answer_with_a_name(&layer),
        Answer::Present,
        "once is enough"
    );
}

#[test]
fn a_named_space_and_no_space_are_answered_as_they_are() {
    let layer = CAMetalLayer::new();
    answer_with_a_name(&layer);
    layer.setColorspace(None);
    assert!(layer.colorspace().is_none(), "no space stays none");

    // SAFETY: a CoreGraphics string constant, valid for the process lifetime.
    let name = unsafe { kCGColorSpaceExtendedLinearSRGB };
    let space = CGColorSpace::with_name(Some(name)).expect("Core Graphics has the space");
    tag_hdr(&layer, &space);
    assert_eq!(layer.colorspace().as_deref(), Some(&*space));
}

#[test]
fn a_layer_of_another_class_keeps_it_and_answers_with_a_name() {
    let hook = HookLayer::new();
    let layer: &CAMetalLayer = &hook;
    let space = space_without_a_name();
    tag_hdr(layer, &space);
    assert_eq!(answer_with_a_name(layer), Answer::AddedToClass);
    assert_eq!(class_of(layer), HookLayer::class(), "nextDrawable stays");
    assert!(answered_name(layer).is_some());
    assert_eq!(real_colorspace(layer).as_deref(), Some(&*space));
    assert_eq!(answer_with_a_name(layer), Answer::Present);
}

#[test]
fn a_getter_of_the_class_is_not_replaced() {
    let own = GetterLayer::new();
    let layer: &CAMetalLayer = &own;
    assert_eq!(answer_with_a_name(layer), Answer::Refused);
    assert_eq!(class_of(layer), GetterLayer::class());
}

#[test]
fn a_second_thread_that_adds_the_same_getter_is_not_refused() {
    let getter = getter_of(NamedColorspaceLayer::class(), Sel::register(COLORSPACE));
    assert!(add_getter(HookLayer::class(), getter));
    assert!(
        add_getter(HookLayer::class(), getter),
        "the class has the getter, whichever thread added it"
    );
    assert!(!add_getter(GetterLayer::class(), getter));
}

#[test]
fn an_observed_layer_keeps_the_observers_subclass_and_answers_with_a_name() {
    let layer = CAMetalLayer::new();
    let observer = Observer::new();
    let key = NSString::from_str("contentsScale");
    // SAFETY: the observer and the layer outlive the registration, which ends
    // below; the key never changes in between, so nothing is delivered.
    unsafe {
        layer.addObserver_forKeyPath_options_context(
            &observer,
            &key,
            NSKeyValueObservingOptions::empty(),
            core::ptr::null_mut(),
        );
    }
    let kvo_class = class_of(&layer);
    tag_hdr(&layer, &space_without_a_name());
    let answer = answer_with_a_name(&layer);
    let (class, name) = (class_of(&layer), answered_name(&layer));
    // SAFETY: the registration made above, ended once.
    unsafe { layer.removeObserver_forKeyPath(&observer, &key) };
    assert_ne!(
        kvo_class,
        CAMetalLayer::class(),
        "the observer subclassed it"
    );
    assert_eq!(answer, Answer::AddedToClass);
    assert_eq!(class, kvo_class, "the observer keeps its subclass");
    assert!(name.is_some());
}

#[test]
fn the_file_name_alone_names_the_overlay() {
    assert!(names_the_overlay(
        b"/Steam.AppBundle/Steam/Contents/MacOS/gameoverlayrenderer.dylib"
    ));
    assert!(names_the_overlay(b"gameoverlayrenderer.dylib"));
    assert!(!names_the_overlay(
        b"/gameoverlayrenderer.dylib/libother.dylib"
    ));
    assert!(!names_the_overlay(b"/lib/notgameoverlayrenderer.dylib"));
    assert!(!names_the_overlay(b""));
}

#[test]
fn a_process_without_the_overlay_keeps_the_plain_class() {
    let layer = CAMetalLayer::new();
    cover_layer(&layer);
    assert_eq!(class_of(&layer), CAMetalLayer::class());
}

#[test]
fn an_overlay_inserted_at_launch_reads_a_name() {
    let library = StandIn::build("launch");
    run_overlay_child(&library, |child| {
        child.env("DYLD_INSERT_LIBRARIES", &library.path);
    });
}

#[test]
fn an_overlay_loaded_after_the_layer_reads_a_name() {
    let library = StandIn::build("late");
    run_overlay_child(&library, |_| {});
}

/// The child process of the two tests above: a registered HDR layer and the stand-in.
///
/// It owns its process, so the library it loads and the record it registers
/// meet no other test's. The stand-in is loaded here unless the parent had
/// dyld insert it, and its constructor then reads the layer as well.
#[test]
#[ignore = "run by the tests that build the overlay stand-in"]
fn overlay_child() {
    let path = PathBuf::from(std::env::var_os(LIBRARY_VARIABLE).expect("the parent names it"));
    let inserted = std::env::var_os("DYLD_INSERT_LIBRARIES").is_some();
    let layer = CAMetalLayer::new();
    let space = space_without_a_name();
    tag_hdr(&layer, &space);
    let view = attachment::test_address_block();
    let address = Retained::as_ptr(&layer) as usize;
    attachment::register(
        view,
        address,
        &attachment::AttachLatches {
            hwnd: 0x40,
            flags: attachment::AttachFlags::empty(),
            color_space: ColorSpacePolicy::Passthrough,
            pacing_bits: 0,
            backing_scale: 1,
            backing_scale_sink: 0,
            cursor_kick_sink: 0,
            client_surface_request_sink: 0,
            screen_sizes_sink: 0,
            client_surface: 0,
        },
    );
    cover_layer(&layer);
    if !inserted {
        assert_eq!(
            class_of(&layer),
            CAMetalLayer::class(),
            "a process without the overlay keeps the plain class"
        );
        // SAFETY: this process runs this one test, and no other thread of it
        // reads or writes the environment.
        unsafe { std::env::set_var(LAYER_VARIABLE, format!("{address:x}")) };
    }
    // SAFETY: the stand-in's constructor reads the live layer named above, or
    // ran at launch, when no layer was named.
    let library = unsafe { Library::new(&path) }.expect("the stand-in loads");
    // SAFETY: the stand-in defines the function with this signature.
    let commit: Symbol<'_, unsafe extern "C" fn(*const CAMetalLayer) -> i32> =
        unsafe { library.get(b"overlay_commit\0") }.expect("the stand-in exports its read");
    // SAFETY: the layer is live and the function only reads it.
    let is_pq = unsafe { commit(Retained::as_ptr(&layer)) };
    assert_eq!(is_pq, 0, "the overlay takes the layer for one without PQ");
    assert_eq!(class_of(&layer), NamedColorspaceLayer::class());
    assert_eq!(real_colorspace(&layer).as_deref(), Some(&*space));

    let next = CAMetalLayer::new();
    tag_hdr(&next, &space);
    cover_layer(&next);
    // SAFETY: as above, on a layer attached with the overlay loaded.
    let is_pq = unsafe { commit(Retained::as_ptr(&next)) };
    assert_eq!(is_pq, 0, "the next device's layer answers too");
    attachment::unregister(view);
}

/// The stand-in library, built into a directory of its own that goes with it.
struct StandIn {
    dir: PathBuf,
    path: PathBuf,
}

impl StandIn {
    /// Build the stand-in under the overlay's file name, for the test `tag`.
    fn build(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("mtld3d-steam-overlay-{}-{tag}", std::process::id()));
        fs::create_dir_all(&dir).expect("a directory for the stand-in");
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/metal/macdrv/steam_overlay/tests/gameoverlayrenderer.c");
        let path = dir.join("gameoverlayrenderer.dylib");
        let output = Command::new("cc")
            .args(["-dynamiclib", "-framework", "CoreFoundation"])
            .args(["-framework", "CoreGraphics", "-lobjc", "-o"])
            .args([&path, &source])
            .output()
            .expect("run the C compiler");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Self { dir, path }
    }
}

impl Drop for StandIn {
    fn drop(&mut self) {
        // A directory left behind in the temporary directory fails no test.
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Run [`overlay_child`] against `library` in a process `configure` prepares.
fn run_overlay_child(library: &StandIn, configure: impl FnOnce(&mut Command)) {
    let mut child = Command::new(std::env::current_exe().expect("test executable"));
    child
        .args([
            "--exact",
            "metal::macdrv::steam_overlay::tests::overlay_child",
            "--ignored",
            "--nocapture",
        ])
        .env(LIBRARY_VARIABLE, &library.path)
        .env_remove(LAYER_VARIABLE)
        .env_remove("DYLD_INSERT_LIBRARIES");
    configure(&mut child);
    let output = child.output().expect("run the child test");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && text.contains("1 passed"),
        "{}: {text}{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}
