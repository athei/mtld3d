//! The `CAMetalLayer` code that does not depend on how the layer was obtained.
//!
//! It holds the attach request and answer, the layer settings both attach
//! paths apply, present pacing, host-time conversion and drawable sizing; the
//! panel cap itself is `mtld3d_shared::render_size`'s, which the API side
//! sizes a back buffer with too. None of it depends on Wine or `AppKit`.

use std::time::{Duration, Instant};

use log::debug;
use mtld3d_shared::{
    micro_hertz::{self, MICRO_HZ_PER_HZ},
    mtl::{ColorSpacePolicy, SoftwareCursorPolicy},
};

use super::bounded_cast;

/// How far apart a clock's period and the display's may be and still count as one rate, relative.
///
/// 50 ppm: a 59.94 Hz clock on a display at 60000/1001 Hz (1 ppm off) has a
/// refresh for every frame, a 120 Hz clock on a 119.9994 Hz one does too
/// (5 ppm), a 144 Hz clock on a 120 Hz one does not.
const RATE_TOLERANCE: f64 = 50e-6;

/// How long after its tick a clocked frame asks the display to show it.
///
/// The show thread commits a frame as soon as it has a drawable, mostly a
/// period or more before the tick, so the target time follows from the tick
/// alone and the commit's jitter does not pick the refresh. Never more than
/// one clock period ([`PresentClock::show_target`]). 6.25 ms is no steadier
/// and 2.5 ms later to the screen.
const CLOCK_SHOW_HEADROOM: Duration = Duration::from_millis(4);

/// How far apart the two reads of a clock pair may lie: a pair nothing interrupted is closer.
const CLOCK_PAIR_GAP: Duration = Duration::from_micros(10);

/// The most pairs [`closest_pair`] reads for one no wider than [`CLOCK_PAIR_GAP`].
const CLOCK_PAIR_READS: u32 = 4;

/// Drawables the layer hands out before one has to come back from the display.
///
/// Three explicit drawables; two starves at 120 Hz under jitter. The count is
/// fixed: `maximumDrawableCount` takes only 2 or 3, so it cannot follow the
/// device's frame latency, which the API thread bounds on its own.
pub const DRAWABLE_POOL_DEPTH: usize = 3;

/// Present-throttle request resolved PE-side.
///
/// The guest's vsync ask (`D3DPRESENT_PARAMETERS::PresentationInterval`
/// mapped through `display_sync_for`) plus the effective frame-rate ceiling
/// (`0` = uncapped): the lower of the user's `present.maxFps` from
/// `mtld3d.conf` and the rate a divided interval (TWO/THREE/FOUR) asks for.
/// Bundled so the attach/Reset entry points stay inside clippy's
/// `too_many_arguments` threshold.
pub struct PresentPacing {
    /// `true` for every presentation interval but IMMEDIATE.
    ///
    /// Caps presents at the panel ceiling when set.
    pub vsync_requested: bool,
    /// Effective frame-rate ceiling in Hz; `0` = uncapped.
    ///
    /// When both this and vsync are active the lower rate wins.
    pub max_fps: u32,
    /// The refresh rate a fullscreen vsync device's request names in Hz; `0` = none.
    ///
    /// Applies only on a panel whose rate is a whole multiple of it
    /// ([`mode_refresh_periods`]), unlike `max_fps`, which always holds.
    pub mode_hz: u32,
}

/// Derive the present-throttle duration from the panel ceiling and the PE-side pacing request.
///
/// A vsync request (any interval but IMMEDIATE) contributes `1 / panel_max_hz`, capping
/// presents at the panel ceiling; on `ProMotion` the system fills the gap
/// with adaptive cadence below that. A non-zero `max_fps` contributes
/// `1 / max_fps` regardless of the vsync state. The throttle takes the
/// longest of the durations, so the lowest frame rate always wins; when
/// none contributes (IMMEDIATE + uncapped, or a zero / unknown
/// `panel_max_hz` with no user cap) the result is `0.0` for unthrottled
/// free-run.
///
/// Under vsync, a mode rate the panel's rate is a whole multiple of, two or
/// more refreshes per frame ([`mode_refresh_periods`]), contributes
/// `1 / ceil(panel_max_hz / N)`, so the frame lands on every `N`th refresh.
/// The quotient rounds up because a minimum a little shorter than `N`
/// periods still lands on the `N`th refresh, while one a little longer slips
/// to the next. Any other mode rate contributes nothing: on a fixed-rate
/// panel the minimum would land on the refresh after it, so the game would
/// present slower than it asked, 48 fps for 60 on a 144 Hz panel.
pub fn min_present_duration(panel_max_hz: f64, pacing: &PresentPacing) -> f64 {
    let vsync = pacing.vsync_requested && panel_max_hz > 0.0;
    let vsync_duration = if vsync { 1.0 / panel_max_hz } else { 0.0 };
    let cap_duration = if pacing.max_fps > 0 {
        1.0 / f64::from(pacing.max_fps)
    } else {
        0.0
    };
    let mode_duration = match mode_refresh_periods(panel_max_hz, pacing.mode_hz) {
        Some(periods) if vsync && periods >= 2 => 1.0 / (panel_max_hz / f64::from(periods)).ceil(),
        _ => 0.0,
    };
    vsync_duration.max(cap_duration).max(mode_duration)
}

/// The widest mode rate [`pack_pacing`] keeps, the 31 bits left above the request and the cap.
const PACKED_MODE_HZ_MAX: u32 = (1 << 31) - 1;

/// How many panel refreshes one frame of a `mode_hz` mode spans, when that is a whole number.
///
/// `None` when either rate is 0 or unknown, or when the panel's rate is no
/// whole multiple of the mode's. The count is the quotient rounded to the
/// nearest whole number, and the multiple may be off by 1 Hz per refresh it
/// spans: Win32 names a 59.94 Hz timing 59, so 59 on a 120 Hz panel and 60 on
/// a 119 Hz one both mean every second refresh.
pub fn mode_refresh_periods(panel_max_hz: f64, mode_hz: u32) -> Option<u32> {
    let known = panel_max_hz > 0.0 && mode_hz > 0;
    if !known {
        return None;
    }
    let mode = f64::from(mode_hz);
    let periods = bounded_cast::f64_to_u32_saturating((panel_max_hz / mode).round());
    let span = f64::from(periods);
    (periods >= 1 && span.mul_add(-mode, panel_max_hz).abs() <= span).then_some(periods)
}

/// Whether the panel's own period paces a device whose fullscreen mode rate it cannot.
///
/// True under vsync when the request names a mode rate, the panel's rate is
/// known and no whole multiple of it ([`mode_refresh_periods`]), and no
/// frame-rate ceiling paces slower than the panel. Then presents follow the
/// panel's rate rather than the requested one, which the user can fix by
/// setting the display to a whole multiple of it.
pub fn mode_rate_left_to_the_panel(panel_max_hz: f64, pacing: &PresentPacing) -> bool {
    let named = pacing.vsync_requested && pacing.mode_hz > 0 && panel_max_hz > 0.0;
    let panel_paces = pacing.max_fps == 0 || f64::from(pacing.max_fps) >= panel_max_hz;
    named && panel_paces && mode_refresh_periods(panel_max_hz, pacing.mode_hz).is_none()
}

/// The present clock a window's presents are released on, beside the display's rate.
///
/// Eight bytes, so an attachment record holds it in one atomic word
/// ([`PresentClock::to_bits`]) and a present never reads one clock's rate
/// beside another display's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentClock {
    /// The rate presents are released at, in micro-hertz; never 0.
    pub rate_micro_hz: u32,
    /// The precise rate of the display under the window, in micro-hertz; 0 = unknown.
    pub display_micro_hz: u32,
}

impl PresentClock {
    /// The word an attachment record holds for a clock at `rate_micro_hz` on `display_micro_hz`.
    ///
    /// The rate is the high half, so a rate of 0 reads back as no clock
    /// ([`Self::from_bits`]) while the display's rate stays known.
    #[must_use]
    pub fn to_bits(rate_micro_hz: u32, display_micro_hz: u32) -> u64 {
        (u64::from(rate_micro_hz) << 32) | u64::from(display_micro_hz)
    }

    /// Read back what [`Self::to_bits`] wrote; `None` when the rate is 0.
    #[must_use]
    pub fn from_bits(bits: u64) -> Option<Self> {
        let rate_micro_hz = u32::try_from(bits >> 32).expect("32 bits remain above the shift");
        let display_micro_hz =
            u32::try_from(bits & u64::from(u32::MAX)).expect("masked to u32::MAX");
        (rate_micro_hz != 0).then_some(Self {
            rate_micro_hz,
            display_micro_hz,
        })
    }

    /// Seconds between two ticks.
    #[must_use]
    pub fn period_secs(self) -> f64 {
        1.0 / micro_hertz::hz(self.rate_micro_hz)
    }

    /// The display's refresh period when the clock outruns the display, `None` otherwise.
    ///
    /// A clock whose period is shorter than the display's beyond
    /// [`RATE_TOLERANCE`] releases more frames than the display has
    /// refreshes, so a frame that finds no refresh free is dropped
    /// (`attachment::takes_refresh`). `None` while the display's rate is
    /// unknown.
    #[must_use]
    pub fn outrun_refresh(self) -> Option<Duration> {
        if self.display_micro_hz == 0 {
            return None;
        }
        let refresh_secs = 1.0 / micro_hertz::hz(self.display_micro_hz);
        if self.period_secs() >= refresh_secs * (1.0 - RATE_TOLERANCE) {
            return None;
        }
        Duration::try_from_secs_f64(refresh_secs).ok()
    }

    /// When a frame with tick `tick`, committed at `now`, asks to be shown.
    ///
    /// The tick plus [`CLOCK_SHOW_HEADROOM`], capped at one clock period, so
    /// the target follows from the tick alone. A frame committed later than
    /// that targets `now`, the next refresh: never a time in the past.
    #[must_use]
    pub fn show_target(self, tick: Instant, now: Instant) -> Instant {
        let headroom = Duration::try_from_secs_f64(self.period_secs())
            .map_or(CLOCK_SHOW_HEADROOM, |period| {
                period.min(CLOCK_SHOW_HEADROOM)
            });
        tick.checked_add(headroom).unwrap_or(tick).max(now)
    }
}

/// The current moment on the presenter's clock and as a `CACurrentMediaTime` host time.
///
/// Read back to back, so an `Instant` converts to host time through the pair
/// ([`host_seconds_at`]). A thread descheduled between the two reads would
/// shift every time converted through them by as long, so [`closest_pair`]
/// reads them again.
pub fn host_clock_now() -> (Instant, f64) {
    closest_pair(|| {
        let now = Instant::now();
        let host_now = objc2_quartz_core::CACurrentMediaTime();
        (now.elapsed(), (now, host_now))
    })
}

/// `at` as a `CACurrentMediaTime` host time, through one moment `now` read as `host_now`.
pub fn host_seconds_at(at: Instant, now: Instant, host_now: f64) -> f64 {
    if at >= now {
        host_now + at.duration_since(now).as_secs_f64()
    } else {
        host_now - now.duration_since(at).as_secs_f64()
    }
}

/// A rate in hertz as micro-hertz, rounded and saturated; 0 for an unknown or negative rate.
pub fn micro_hz(hz: f64) -> u32 {
    bounded_cast::f64_to_u32_saturating((hz * f64::from(MICRO_HZ_PER_HZ)).round())
}

/// Fold a [`PresentPacing`] into the one word an attachment record holds for it.
///
/// The vsync request is the low bit, the frame cap the 32 bits above it and
/// the mode rate the 31 bits above that, so the three are written and read as
/// a unit. A mode rate past 31 bits saturates: any rate above the panel's is
/// no whole fraction of it and paces nothing, so the saturated value paces
/// exactly as the real one would.
pub fn pack_pacing(pacing: &PresentPacing) -> u64 {
    (u64::from(pacing.mode_hz.min(PACKED_MODE_HZ_MAX)) << 33)
        | (u64::from(pacing.max_fps) << 1)
        | u64::from(pacing.vsync_requested)
}

/// Read back what [`pack_pacing`] wrote.
pub fn unpack_pacing(bits: u64) -> PresentPacing {
    let max_fps = u32::try_from((bits >> 1) & u64::from(u32::MAX))
        .expect("masked to u32::MAX on the line above");
    let mode_hz = u32::try_from(bits >> 33).expect("31 bits remain above the cap");
    PresentPacing {
        vsync_requested: bits & 1 != 0,
        max_fps,
        mode_hz,
    }
}

/// Everything the PE side's `AttachMetalLayer` request carries in.
///
/// Bundled so the entry point stays inside clippy's `too_many_arguments`
/// threshold, the same reason [`PresentPacing`] exists.
pub struct LayerAttachRequest {
    /// The guest window the layer is attached to.
    pub hwnd: u64,
    /// Back-buffer width, for the geometry log line.
    pub width: u32,
    /// Back-buffer height, for the geometry log line.
    pub height: u32,
    /// The guest's vsync ask, the frame-rate ceiling and the mode rate.
    pub pacing: PresentPacing,
    /// The present clock's rate in micro-hertz, `0` = no clock.
    pub clock_micro_hz: u32,
    /// `color.hdr.enable` from `mtld3d.conf`.
    pub hdr_enable: bool,
    /// `color.space` from `mtld3d.conf`.
    pub color_space: ColorSpacePolicy,
    /// Address of the PE-side `AtomicU32` that receives a changed backing scale.
    ///
    /// Recorded on the attachment record and written only while that record
    /// is live. `0` leaves the display-follow path with nothing to publish
    /// into, which is what a headless smoke test that never built one looks
    /// like.
    pub backing_scale_sink_ptr: u64,
    /// Where a cursor re-apply request is written on the PE side, `0` = nowhere.
    pub cursor_kick_sink_ptr: u64,
    /// Where a client surface present request is written on the PE side, `0` = nowhere.
    pub client_surface_request_sink_ptr: u64,
    /// Where the window's screen sizes are published on the PE side, `0` = nowhere.
    pub screen_sizes_sink_ptr: u64,
    /// `cursor.software`, resolved by attach against the layer mode it picks.
    pub software_cursor: SoftwareCursorPolicy,
}

/// What attach answers the PE side about the display and the cursor.
pub struct DisplayCaps {
    /// The layer's `contentsScale` rounded + clamped to `[1, 8]`: 2 in retina mode, else 1.
    pub backing_scale: u32,
    /// Whether the device draws its cursor through the overlay window.
    ///
    /// `cursor.software` resolved against the layer mode; `Auto` follows HDR.
    pub software_cursor_active: bool,
    /// The native pixel size of the panel under the window's screen, `None` = unknown.
    pub panel: Option<(u32, u32)>,
    /// The screen's frame at the layer's scale ([`backing_pixels`]), `None` = unknown.
    pub backing: Option<(u32, u32)>,
}

/// Host-time seconds (`CFTimeInterval`) to nanoseconds, saturating.
///
/// `presentedTime` is a `CACurrentMediaTime`-based host time; a session's
/// uptime in nanoseconds sits far below `u64::MAX`.
pub fn host_seconds_to_ns(secs: f64) -> u64 {
    bounded_cast::f64_to_u64_saturating(secs * 1e9)
}

/// The sizes of the screen under a window, which cap its drawable.
///
/// Published together by the main thread and read together by the
/// presenter, so the pair always names one screen.
pub struct ScreenPixels {
    /// The panel's native pixel size, `None` = unknown.
    pub panel: Option<(u32, u32)>,
    /// The screen's frame in points, `None` = unknown.
    ///
    /// Points rather than pixels: the reader multiplies by the layer's own
    /// `contentsScale` ([`backing_pixels`]), the same scale it reads for the
    /// layer's size, so a retina-mode change cannot leave the two at
    /// different scales. The screen's `backingScaleFactor` would be wrong for
    /// a layer winemac keeps at scale 1 on a 2x screen.
    pub frame: Option<(u32, u32)>,
}

impl ScreenPixels {
    /// Nothing known yet: the drawable keeps the layer's own size.
    pub const UNKNOWN: Self = Self {
        panel: None,
        frame: None,
    };

    /// Fold both sizes into one word, 16 bits per dimension; a size that does not fit is unknown.
    #[must_use]
    pub fn pack(&self) -> u64 {
        let half = |size: Option<(u32, u32)>| {
            size.and_then(|(width, height)| {
                Some(
                    (u64::from(u16::try_from(width).ok()?) << 16)
                        | u64::from(u16::try_from(height).ok()?),
                )
            })
            .unwrap_or(0)
        };
        (half(self.panel) << 32) | half(self.frame)
    }

    /// Read back what [`Self::pack`] wrote.
    #[must_use]
    pub fn unpack(bits: u64) -> Self {
        let half = |half: u64| {
            let width = u32::try_from((half >> 16) & 0xffff).expect("masked to 16 bits");
            let height = u32::try_from(half & 0xffff).expect("masked to 16 bits");
            (width != 0 && height != 0).then_some((width, height))
        };
        Self {
            panel: half(bits >> 32),
            frame: half(bits & 0xffff_ffff),
        }
    }
}

/// A screen frame in points, in the pixels of a layer at `scale`; `None` when unknown or empty.
#[must_use]
pub fn backing_pixels(frame: Option<(u32, u32)>, scale: f64) -> Option<(u32, u32)> {
    let (width, height) = frame?;
    let pixels = points_to_pixels(f64::from(width), f64::from(height), scale);
    (pixels.0 != 0 && pixels.1 != 0).then_some(pixels)
}

/// The drawable size the layer's own geometry asks for: `bounds × contentsScale`.
///
/// `(0, 0)` while the view has no frame yet, which the callers treat as "no
/// answer" rather than a size.
pub fn natural_drawable_size(layer: &objc2_quartz_core::CAMetalLayer) -> (u32, u32) {
    let bounds = layer.bounds();
    points_to_pixels(bounds.size.width, bounds.size.height, layer.contentsScale())
}

/// The drawable size the layer's geometry asks for ([`drawable_sizes`]), beside the layer's own.
pub struct DrawableSizes {
    /// The layer's `bounds × contentsScale`.
    pub natural: (u32, u32),
    /// The size the layer's geometry asks for: `natural`, or its panel cap.
    pub drawable: (u32, u32),
    /// The screen's frame at the layer's scale, the backing the cap was taken against.
    pub backing: Option<(u32, u32)>,
}

/// Point `drawableSize` at the layer's own backing store, capped at the panel.
///
/// `CAMetalLayer` documents `drawableSize` as defaulting to `bounds ×
/// contentsScale`, but it captures that once and does **not** follow the
/// layer afterwards: a freshly created wine metal view reports a real
/// `bounds` beside a `0x0` `drawableSize`. So the value has to be pushed,
/// and pushed again whenever the window resizes.
///
/// A direct present calls this before every `nextDrawable`, which is what
/// keeps the drawable equal to the backing store without waiting for a
/// `WM_SIZE` to make its way through the guest. The size is
/// [`drawable_sizes`]'s, written by [`apply_drawable_size`]. Degenerate
/// geometry is left alone rather than written as a zero size Metal would
/// reject, and answers `None`.
pub fn sync_drawable_size(
    layer: &objc2_quartz_core::CAMetalLayer,
    screen: &ScreenPixels,
    source: Option<(u32, u32)>,
) -> Option<DrawableSizes> {
    let sizes = drawable_sizes(layer, screen, source)?;
    apply_drawable_size(layer, sizes.drawable);
    Some(sizes)
}

/// The drawable size the layer's geometry asks for, capped at the panel; reads the layer only.
///
/// `None` for degenerate geometry. `screen` and `source` feed
/// [`panel_drawable_size`](mtld3d_shared::render_size::panel_drawable_size):
/// in a scaled display mode the drawable is the panel's share of the layer
/// rather than the backing store's, when the frame fits it.
///
/// No setter: a clocked present measures here on the presenter thread and
/// leaves the write to the show thread ([`apply_drawable_size`]), because
/// `setDrawableSize:` with a new size waits while another thread is inside
/// `nextDrawable` on the same layer, and these getters do not. Reading
/// `bounds`/`contentsScale` off the main thread races an in-flight `AppKit`
/// resize; the cost of losing that race is one frame at the previous size,
/// corrected on the next present.
pub fn drawable_sizes(
    layer: &objc2_quartz_core::CAMetalLayer,
    screen: &ScreenPixels,
    source: Option<(u32, u32)>,
) -> Option<DrawableSizes> {
    let bounds = layer.bounds();
    let scale = layer.contentsScale();
    let natural = points_to_pixels(bounds.size.width, bounds.size.height, scale);
    if natural.0 == 0 || natural.1 == 0 {
        return None;
    }
    let backing = backing_pixels(screen.frame, scale);
    let drawable =
        mtld3d_shared::render_size::panel_drawable_size(natural, backing, screen.panel, source);
    Some(DrawableSizes {
        natural,
        drawable,
        backing,
    })
}

/// Write `size` into the layer's `drawableSize` unless it is that already.
///
/// Called on the thread that next calls `nextDrawable` on the layer, before
/// it: the presenter for a direct present, the show thread for a clocked
/// one. Writing is not free (the layer drops its drawable pool), hence the
/// compare first. It touches the layer alone, never the view it backs:
/// `drawableSize` is `CAMetalLayer`'s own and asks the view for no action,
/// unlike an animatable property, so the write needs no main-thread hop. A
/// layer write off the main thread would open an implicit transaction there,
/// and neither thread has a run loop to commit one, so the write rides an
/// explicit transaction of its own, committed at once with actions off; only
/// a resize pays for it, since the compare returns first on every other
/// present.
pub fn apply_drawable_size(layer: &objc2_quartz_core::CAMetalLayer, size: (u32, u32)) {
    use objc2_core_foundation::CGSize;
    use objc2_quartz_core::CATransaction;

    let (native_w, native_h) = size;
    let current = layer.drawableSize();
    let width = f64::from(native_w);
    let height = f64::from(native_h);
    if (current.width - width).abs() <= 0.0 && (current.height - height).abs() <= 0.0 {
        return;
    }
    debug!(
        target: super::command::PRESENT_LOG_TARGET,
        "present: drawable resized {:.0}x{:.0} -> {native_w}x{native_h}",
        current.width,
        current.height,
    );
    CATransaction::begin();
    CATransaction::setDisableActions(true);
    layer.setDrawableSize(CGSize { width, height });
    CATransaction::commit();
}

/// The first pair `read` gives no wider than [`CLOCK_PAIR_GAP`], else the closest one.
///
/// `read` gives a pair with how long reading it took, and is called at most
/// [`CLOCK_PAIR_READS`] times.
fn closest_pair<T>(mut read: impl FnMut() -> (Duration, T)) -> T {
    let (mut gap, mut closest) = read();
    for _ in 1..CLOCK_PAIR_READS {
        if gap <= CLOCK_PAIR_GAP {
            break;
        }
        let (again_gap, again) = read();
        if again_gap < gap {
            (gap, closest) = (again_gap, again);
        }
    }
    closest
}

/// A size in points at `scale`, rounded to whole pixels and saturated to `u32`.
fn points_to_pixels(width: f64, height: f64, scale: f64) -> (u32, u32) {
    (
        bounded_cast::f64_to_u32_saturating((width * scale).round()),
        bounded_cast::f64_to_u32_saturating((height * scale).round()),
    )
}

/// Apply the layer settings that do not depend on how the layer was obtained.
///
/// Both attach paths apply them on the main thread.
pub fn apply_shared_settings(layer: &objc2_quartz_core::CAMetalLayer) {
    use objc2_core_graphics::CGColor;
    use objc2_quartz_core::kCAGravityResize;

    // Games are fullscreen-style: no alpha blending with desktop.
    layer.setOpaque(true);
    // Gravity decides how Core Animation fits a drawable that is not the size
    // of the layer's backing store. In a scaled display mode the drawable is
    // capped at the panel's pixels (`sync_drawable_size`), which keeps the
    // panel's aspect, and that differs from the layer's by up to about 0.1 %:
    // aspect-fit would leave a 1 px bar, so the drawable is stretched over the
    // whole layer. An uncapped drawable is the backing store's size, and
    // gravity is inert. During a live resize the previous drawable is
    // stretched over the new bounds until the next present resizes it. The
    // magnification filter follows the screen in the main-thread refresh
    // (`follow_screen_pixels`).
    //
    // SAFETY: `kCAGravityResize` is a CoreAnimation string constant with
    // static storage duration, an immutable global the framework
    // initialised before `main`.
    let gravity = unsafe { kCAGravityResize };
    layer.setContentsGravity(gravity);
    let backdrop = CGColor::new_generic_gray(0.0, 1.0);
    layer.setBackgroundColor(Some(&backdrop));
    // Nothing reads the drawable. Every guest read of the frame (a lock,
    // `GetRenderTargetData`, `StretchRect`, `GetFrontBufferData`) goes to the
    // persistent back-buffer texture, and present only writes the drawable,
    // through render passes. A framebuffer-only drawable stays compressible
    // and eligible for direct-to-display; one that is not keeps an EDR layer
    // in the compositor.
    layer.setFramebufferOnly(true);
    // We always disable Metal-side vsync and instead throttle presents
    // via `presentDrawable:afterMinimumDuration:` set to `1/panel_max_hz`
    // when the guest asked for vsync. On a fixed-Hz panel that matches
    // the old "snap to vblank" cadence; on a ProMotion panel the system
    // adapts the panel rate down to whatever sub-max cadence the API
    // thread sustains under the cap (transparent VRR): fractional
    // production rates land at their actual rate instead of being
    // rounded down to the next vsync divisor. PE-side
    // `D3DPRESENT_INTERVAL_*` mapping (`display_sync_for`): every
    // interval but IMMEDIATE → vsync requested, IMMEDIATE → free-run.
    // A divided interval (TWO/THREE/FOUR) arrives as a frame-rate
    // ceiling, folded PE-side with the user's `present.maxFps` into
    // the one ceiling that rides the same throttle: the lower rate
    // wins, and it also bounds the IMMEDIATE free-run. The refresh rate
    // a fullscreen request names arrives apart and paces only on a panel
    // that is a whole multiple of it (`min_present_duration`). The
    // duration itself is derived by the caller and kept on the
    // attachment record.
    layer.setDisplaySyncEnabled(false);
    layer.setMaximumDrawableCount(DRAWABLE_POOL_DEPTH);
    // Default true; surface stalls surface as errors, not hangs.
    layer.setAllowsNextDrawableTimeout(true);
    // Default false; no AppKit surface sync needed.
    layer.setPresentsWithTransaction(false);
    // The drawable is the layer's own backing store, never the guest's
    // back-buffer size: a drawable the layer has to rescale into its
    // backing store is a second resample, after whatever present already
    // did, with a phase we do not control. Owning the resample ourselves is
    // what keeps the frame on the pixel grid the screen actually has.
    // Present re-syncs this before every `nextDrawable`, capped at the panel
    // once the screen's sizes are known; the push here is so the first frame
    // does not have to.
    sync_drawable_size(layer, &ScreenPixels::UNKNOWN, None);
}

#[cfg(test)]
mod tests;
