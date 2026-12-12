//! A clocked window resized while the show thread is inside `nextDrawable`.
//!
//! `setDrawableSize:` with a new size waits while another thread loops in
//! `nextDrawable` on the same layer, for as long as the two contend, which
//! is anything from a few milliseconds to the loop's end. A clocked frame's
//! presenter therefore only measures the layer, and the show thread sizes
//! the drawable before its own `nextDrawable`. Since the wait's length
//! varies, the presenter's side is pinned by the layer's drawable size,
//! which it must leave alone, and its time only bounded. The layer here is
//! outside a window, made on the default device; the tests skip without
//! one. Its bounds are already the new size and its drawable the old one,
//! which is what a resize leaves.

use mtld3d_shared::mtl::PresentDebugFlags;
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_quartz_core::CATransaction;

use super::*;
use crate::metal::presenter::{PresentPacket, present_clocked};

/// The drawable size before the resize.
const OLD: (u32, u32) = (64, 32);
/// The layer's bounds after the resize, at scale 1.
const NEW: (u32, u32) = (128, 64);
/// The longest the stand-in for the show thread keeps calling `nextDrawable`.
const WAITER_LIMIT: Duration = Duration::from_secs(3);
/// The most a clocked present may take here: its tick is at most one 50 Hz period away.
const PACE_LIMIT: Duration = Duration::from_millis(500);

/// A record on a queue of `device`, which owns the queue's retain, and the queue.
fn record_on(
    device: &ProtocolObject<dyn MTLDevice>,
) -> (
    Arc<DeviceRecord>,
    Retained<ProtocolObject<dyn MTLCommandQueue>>,
) {
    let queue = device
        .newCommandQueue()
        .expect("a queue on the default device");
    // SAFETY: the raw address carries this retain, which the record adopts
    // and releases when it drops.
    let handle =
        unsafe { MetalHandle::<MTLCommandQueueKind>::new(Retained::into_raw(queue) as u64) };
    let record =
        DeviceRecord::new(handle, None, PresentDebugFlags::empty()).expect("a presenter kqueue");
    let queue = record
        .queue()
        .into_retained()
        .expect("the record holds the queue");
    (record, queue)
}

/// A layer of `device` with bounds of [`NEW`] and a drawable of [`OLD`].
fn resized_layer(device: &ProtocolObject<dyn MTLDevice>) -> Retained<CAMetalLayer> {
    let layer = CAMetalLayer::new();
    CATransaction::begin();
    CATransaction::setDisableActions(true);
    layer.setDevice(Some(device));
    layer.setPixelFormat(FORMAT);
    layer.setAllowsNextDrawableTimeout(true);
    layer.setBounds(CGRect {
        origin: CGPoint::default(),
        size: CGSize {
            width: f64::from(NEW.0),
            height: f64::from(NEW.1),
        },
    });
    layer.setDrawableSize(CGSize {
        width: f64::from(OLD.0),
        height: f64::from(OLD.1),
    });
    CATransaction::commit();
    layer
}

/// The layer's drawable size.
fn drawable_size(layer: &CAMetalLayer) -> (f64, f64) {
    let size = layer.drawableSize();
    (size.width, size.height)
}

/// A window on a 50 Hz clock on a 60 Hz display, and the view address that unregisters it.
fn clocked_window(hwnd: u64) -> (usize, Arc<Attachment>, PresentClock) {
    let (view, att) = window(hwnd);
    att.set_display_rate(PAL_CLOCK.display_micro_hz);
    att.set_clock_rate(PAL_CLOCK.rate_micro_hz);
    let clock = att.present_clock().expect("the window is on a clock");
    (view, att, clock)
}

/// Call `nextDrawable` on `layer` and hold every drawable, until `stop` or [`WAITER_LIMIT`].
///
/// A layer outside a window vends a drawable every few milliseconds (about
/// 8 ms with a 120 Hz display), held or not, so the thread spends nearly all
/// its time inside the call, as the show thread does when the compositor is
/// slow to give drawables back.
fn wait_for_drawables(
    layer: MetalHandle<CAMetalLayerKind>,
    started: &AtomicBool,
    stop: &AtomicBool,
) {
    let layer = IntoRetainedLayer::into_retained(layer).expect("the test holds the layer");
    let deadline = Instant::now() + WAITER_LIMIT;
    let mut held = Vec::new();
    started.store(true, Ordering::Release);
    while !stop.load(Ordering::Acquire) && Instant::now() < deadline {
        if let Some(drawable) = objc2::rc::autoreleasepool(|_| layer.nextDrawable()) {
            held.push(drawable);
        }
    }
    drop(held);
}

/// The presenter keeps a clocked frame's pace while the show thread waits, and writes no size.
///
/// The frame has no source texture, so it is dropped after its slot is
/// claimed (`drop-source`); the slot keeps the texture the claim made at the
/// size the presenter measured.
#[test]
fn a_resize_while_the_show_thread_waits_leaves_present_on_its_pace() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let (record, queue) = record_on(&device);
    let (view, att, present_clock) = clocked_window(0x70);
    let layer = resized_layer(&device);
    // SAFETY: a borrowed address; the stand-in takes a retain of its own and
    // the test holds `layer` until the stand-in is joined.
    let borrowed = unsafe { MetalHandle::<CAMetalLayerKind>::new(Retained::as_ptr(&layer) as u64) };
    // SAFETY: the raw address carries this retain, which the packet's `Drop`
    // releases.
    let packet_layer =
        unsafe { MetalHandle::<CAMetalLayerKind>::new(Retained::into_raw(layer.clone()) as u64) };
    let state = record.present();
    state.lock().pending.push_back(PresentPacket {
        seq: 1,
        source: MetalHandle::NULL,
        source_size: NEW,
        layer: packet_layer,
        slot: None,
        view,
        mark: None,
        ready_at: Instant::now(),
    });
    let started = AtomicBool::new(false);
    let stop = AtomicBool::new(false);
    let (sender, receiver) = mpsc::channel();
    let elapsed = thread::scope(|scope| {
        scope.spawn(|| {
            wait_for_drawables(borrowed, &started, &stop);
            let _ = sender.send(());
        });
        while !started.load(Ordering::Acquire) {
            thread::yield_now();
        }
        thread::sleep(PARKED);
        let start = Instant::now();
        present_clocked(&record, &queue, &att, present_clock, 1);
        let elapsed = start.elapsed();
        let looping = receiver.try_recv().is_err();
        stop.store(true, Ordering::Release);
        assert!(looping, "the stand-in looped in nextDrawable throughout");
        elapsed
    });
    assert!(state.lock().pending.is_empty(), "the packet left");
    assert_eq!(
        drawable_size(&layer),
        (f64::from(OLD.0), f64::from(OLD.1)),
        "the presenter wrote no drawable size"
    );
    assert!(elapsed < PACE_LIMIT, "present took {elapsed:?}");
    let key = state.clock.lock().key();
    let slot = att
        .clock_rings()
        .get(key)
        .and_then(|ring| ring.texture(0))
        .expect("the claim made a slot texture");
    assert_eq!(
        (slot.width(), slot.height()),
        (128, 64),
        "the slot is the size the presenter measured"
    );
    stop_and_join(&state.clock);
    unregister(view);
}

/// The show thread sizes the drawable to the frame's slot before it asks for one.
#[test]
fn the_show_thread_sizes_the_drawable_to_the_slot() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let (record, queue) = record_on(&device);
    let (view, att, present_clock) = clocked_window(0x71);
    let layer = resized_layer(&device);
    let clock = &record.present().clock;
    let (slot, _) = claim(clock, &att, NEW, FORMAT, &device).expect("a free slot");
    let frame = ClockFrame::new(
        2,
        Arc::clone(&att),
        layer.clone(),
        slot,
        Instant::now(),
        present_clock,
        (128, 64),
    );
    queue_frame_of(clock, frame);
    #[cfg(not(feature = "presentation-pacer"))]
    let frame = clock.lock().take_front().expect("the queued frame");
    #[cfg(not(feature = "presentation-pacer"))]
    assert_eq!(show(&record, &queue, &frame), Ok(()), "the frame is shown");
    #[cfg(feature = "presentation-pacer")]
    assert!(show_frame(&record, &queue), "the show thread went on");
    #[cfg(feature = "presentation-pacer")]
    assert!(clock.lock().queue.is_empty(), "the frame was taken");
    assert_eq!(
        drawable_size(&layer),
        (f64::from(NEW.0), f64::from(NEW.1)),
        "the drawable is the slot's size"
    );
    #[cfg(not(feature = "presentation-pacer"))]
    drop(frame);
    settle(clock, None);
    stop_and_join(clock);
    unregister(view);
}
