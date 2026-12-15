//! Mapping from a D3D9 `D3DPRESENT_INTERVAL_*` to the pacing a device asks of its layer.
//!
//! The layer paces presents by a minimum duration alone. An interval
//! contributes the vsync request, and a divided interval a frame-rate ceiling
//! on top of it; the user's `present.maxFps` rides the same ceiling. A
//! fullscreen vsync device also hands on the refresh rate its request names,
//! which the unix side applies only on a display whose rate is a whole
//! multiple of it. Under `present.clock` the layer is paced by a clock
//! instead, at a rate the interval sets ([`clock_rate_for`]).

use mtld3d_types::{
    D3DMULTISAMPLE_NONE, D3DPRESENT_BACK_BUFFERS_MAX, D3DPRESENT_BACK_BUFFERS_MAX_EX,
    D3DPRESENT_INTERVAL_DEFAULT, D3DPRESENT_INTERVAL_FOUR, D3DPRESENT_INTERVAL_IMMEDIATE,
    D3DPRESENT_INTERVAL_ONE, D3DPRESENT_INTERVAL_THREE, D3DPRESENT_INTERVAL_TWO,
    D3DPRESENT_PARAMETERS, D3DPRESENTFLAG_DISCARD_DEPTHSTENCIL, D3DPRESENTFLAG_LOCKABLE_BACKBUFFER,
    D3DSWAPEFFECT_COPY, D3DSWAPEFFECT_DISCARD, D3DSWAPEFFECT_FLIPEX,
};

use crate::display_mode::effective_refresh;

/// The side of an additional swap chain whose request and window both leave it zero.
pub const EMPTY_CLIENT_BACK_BUFFER_EXTENT: u32 = 8;

/// Result of mapping a `D3DPRESENT_INTERVAL_*` to the vsync request.
///
/// `Fallthrough` carries the same boolean as a supported choice but
/// signals the caller to fire a `log_once_warn_by!` keyed on the raw
/// input: a bit pattern that names no interval takes this path and paces as
/// `ONE` does, the refresh rate a fullscreen request names included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplaySync {
    On,
    Off,
    Fallthrough,
}

impl DisplaySync {
    #[must_use]
    pub const fn enabled(self) -> bool {
        matches!(self, Self::On | Self::Fallthrough)
    }
}

/// The pacing a device hands its layer: vsync request, frame-rate ceiling and mode rate.
///
/// `max_fps` is in Hz and `0` means no ceiling. It is the effective ceiling
/// ([`effective_max_fps`]), so a divided interval and `present.maxFps` are
/// already folded into it and the unix side sees one number.
///
/// `mode_hz` is the refresh rate a fullscreen vsync device's request names
/// ([`requested_mode_rate`]), `0` for none. It stays apart from the ceiling
/// because the two apply differently: a ceiling always holds, while the mode
/// rate holds only on a display whose rate is a whole multiple of it, which
/// only the unix side knows.
///
/// `clock_micro_hz` is the rate of the present clock ([`clock_rate_for`]),
/// `0` for none. A clocked layer carries no ceiling and no mode rate: the
/// clock alone paces it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerPacing {
    pub display_sync: bool,
    pub max_fps: u32,
    pub mode_hz: u32,
    pub clock_micro_hz: u32,
}

/// Validate the swap-effect, back-buffer-count and presentation-interval fields.
///
/// The `CreateDevice` and `Reset` contract; `false` is the call's
/// `D3DERR_INVALIDCALL`. A plain device takes the swap effects DISCARD, FLIP
/// and COPY and up to [`D3DPRESENT_BACK_BUFFERS_MAX`] back buffers; an
/// extended device also takes OVERLAY and FLIPEX and up to
/// [`D3DPRESENT_BACK_BUFFERS_MAX_EX`]. On both, swap effect 0 is refused,
/// COPY allows one back buffer (a requested 0 resolves to 1), and the
/// interval is one of DEFAULT, ONE, TWO, THREE, FOUR and IMMEDIATE.
#[must_use]
pub const fn present_params_are_valid(pp: &D3DPRESENT_PARAMETERS, extended: bool) -> bool {
    let (highest_swap_effect, max_back_buffers) = if extended {
        (D3DSWAPEFFECT_FLIPEX, D3DPRESENT_BACK_BUFFERS_MAX_EX)
    } else {
        (D3DSWAPEFFECT_COPY, D3DPRESENT_BACK_BUFFERS_MAX)
    };
    if pp.swap_effect < D3DSWAPEFFECT_DISCARD || pp.swap_effect > highest_swap_effect {
        return false;
    }
    if pp.swap_effect == D3DSWAPEFFECT_COPY && pp.back_buffer_count > 1 {
        return false;
    }
    if pp.back_buffer_count > max_back_buffers {
        return false;
    }
    matches!(
        pp.presentation_interval,
        D3DPRESENT_INTERVAL_DEFAULT
            | D3DPRESENT_INTERVAL_ONE
            | D3DPRESENT_INTERVAL_TWO
            | D3DPRESENT_INTERVAL_THREE
            | D3DPRESENT_INTERVAL_FOUR
            | D3DPRESENT_INTERVAL_IMMEDIATE
    )
}

/// Validate the presentation flags against the back buffer's multisample type.
///
/// The `CreateDevice`, `CreateAdditionalSwapChain` and `Reset` contract on
/// both kinds of device; `false` is the call's `D3DERR_INVALIDCALL`. A
/// multisampled surface cannot be locked, so `D3DPRESENTFLAG_LOCKABLE_BACKBUFFER`
/// together with any `MultiSampleType` but `D3DMULTISAMPLE_NONE`
/// (`D3DMULTISAMPLE_NONMASKABLE` included) asks for a back buffer that cannot
/// exist. A `Reset` checks this apart from [`present_params_are_valid`]: it is
/// refused where the new swap chain is built, after a plain device's state
/// returned to its defaults, so the device then needs another `Reset`.
#[must_use]
pub const fn present_flags_are_valid(pp: &D3DPRESENT_PARAMETERS) -> bool {
    pp.flags & D3DPRESENTFLAG_LOCKABLE_BACKBUFFER == 0
        || pp.multi_sample_type == D3DMULTISAMPLE_NONE
}

/// Whether the implicit depth-stencil surface loses its contents at every `Present`.
///
/// `D3DPRESENTFLAG_DISCARD_DEPTHSTENCIL` asks for it; without the flag D3D9
/// keeps the surface's contents across `Present`.
#[must_use]
pub const fn discards_depth_stencil(pp: &D3DPRESENT_PARAMETERS) -> bool {
    pp.flags & D3DPRESENTFLAG_DISCARD_DEPTHSTENCIL != 0
}

/// Whether the implicit swap chain rotates its buffers at every `Present`.
///
/// A swap chain that flips presents back buffer 0, which becomes the front
/// buffer; every other back buffer moves down one index and the previous
/// front buffer becomes the last one. The presented image stays readable
/// through `GetFrontBufferData` while the next frame draws. Two
/// swap chains present by copying instead and keep one buffer:
/// `D3DSWAPEFFECT_COPY`, and a windowed `D3DSWAPEFFECT_DISCARD` chain with
/// one back buffer (a requested 0 resolves to 1), which D3D9 presents as
/// `COPY` does. Every other one flips: `FLIP`, `OVERLAY`, `FLIPEX`, a
/// fullscreen `DISCARD` chain and a windowed `DISCARD` chain with more than
/// one back buffer.
#[must_use]
pub const fn swap_chain_rotates(pp: &D3DPRESENT_PARAMETERS) -> bool {
    if pp.swap_effect == D3DSWAPEFFECT_COPY {
        return false;
    }
    !(pp.swap_effect == D3DSWAPEFFECT_DISCARD && pp.windowed != 0 && pp.back_buffer_count <= 1)
}

/// How many buffers the implicit swap chain keeps.
///
/// A chain that flips ([`swap_chain_rotates`]) keeps each of its back
/// buffers (a requested 0 resolves to 1) and a front buffer. A chain that
/// copies keeps its one back buffer: `D3DSWAPEFFECT_COPY` takes one back
/// buffer alone, and a windowed `D3DSWAPEFFECT_DISCARD` chain copies only
/// when it has one.
#[must_use]
pub const fn swap_chain_buffers(pp: &D3DPRESENT_PARAMETERS) -> u32 {
    if swap_chain_rotates(pp) {
        if pp.back_buffer_count == 0 {
            2
        } else {
            pp.back_buffer_count.saturating_add(1)
        }
    } else {
        1
    }
}

#[must_use]
pub const fn display_sync_for(interval: u32) -> DisplaySync {
    match interval {
        D3DPRESENT_INTERVAL_DEFAULT
        | D3DPRESENT_INTERVAL_ONE
        | D3DPRESENT_INTERVAL_TWO
        | D3DPRESENT_INTERVAL_THREE
        | D3DPRESENT_INTERVAL_FOUR => DisplaySync::On,
        D3DPRESENT_INTERVAL_IMMEDIATE => DisplaySync::Off,
        _ => DisplaySync::Fallthrough,
    }
}

/// How many refresh periods one present of `interval` spans.
///
/// `TWO`, `THREE` and `FOUR` answer 2, 3 and 4. Every other value answers 1:
/// display rate for `DEFAULT` and `ONE`, and nothing to divide for
/// `IMMEDIATE` or a pattern that names no interval. The refresh rate a
/// fullscreen request names is no divisor: it travels apart as
/// [`LayerPacing::mode_hz`].
#[must_use]
pub const fn interval_divisor(interval: u32) -> u32 {
    match interval {
        D3DPRESENT_INTERVAL_TWO => 2,
        D3DPRESENT_INTERVAL_THREE => 3,
        D3DPRESENT_INTERVAL_FOUR => 4,
        _ => 1,
    }
}

/// The refresh rate a fullscreen request names, `0` for none.
///
/// A windowed device names no mode, and a rate of 0 or 1 is Win32's "any"
/// ([`effective_refresh`]). The unix side decides per display whether the
/// rate applies: a fullscreen vsync device presents at it only where the
/// display's rate is a whole multiple of it, as a game counting presents
/// would see on a display set to that mode, and at the display's rate
/// everywhere else.
#[must_use]
pub const fn requested_mode_rate(pp: &D3DPRESENT_PARAMETERS) -> u32 {
    if pp.windowed != 0 {
        return 0;
    }
    effective_refresh(pp.full_screen_refresh_rate_in_hz, 0)
}

/// Whether two intervals ask the layer for the same pacing under one set of present parameters.
///
/// `DEFAULT` and `ONE` do, as does a pattern that names no interval: each
/// asks for vsync with no divisor and hands on the same mode rate.
#[must_use]
pub const fn intervals_pace_alike(a: u32, b: u32) -> bool {
    display_sync_for(a).enabled() == display_sync_for(b).enabled()
        && interval_divisor(a) == interval_divisor(b)
}

/// The frame-rate ceiling in Hz for `interval` on a `refresh_hz` mode, `0` for none.
///
/// A divided interval is a ceiling of `refresh_hz / N`, and the result is the
/// lower of that and `configured` (`present.maxFps`), where `0` on either
/// side means that side sets no ceiling. The quotient rounds up: the ceiling
/// becomes a minimum present duration, and one a little shorter than `N`
/// refresh periods still lands on the `N`th, while one a little longer would
/// slip to the period after it. An undivided interval, or a mode whose rate
/// is unknown (`refresh_hz == 0`), leaves `configured` as it is.
#[must_use]
pub const fn effective_max_fps(interval: u32, refresh_hz: u32, configured: u32) -> u32 {
    let divisor = interval_divisor(interval);
    if divisor == 1 || refresh_hz == 0 {
        return configured;
    }
    let divided = refresh_hz.div_ceil(divisor);
    if configured == 0 || divided < configured {
        divided
    } else {
        configured
    }
}

/// The present clock's rate for `interval` under `present.clock` at `clock_micro_hz`, `0` for none.
///
/// `DEFAULT`, `ONE` and a pattern that names no interval present once per
/// tick, at the clock's rate. `TWO` to `FOUR` present once per second to
/// fourth tick, at the rate divided by the interval and rounded to the
/// nearest micro-hertz. `IMMEDIATE` is not clocked.
#[must_use]
pub const fn clock_rate_for(interval: u32, clock_micro_hz: u32) -> u32 {
    if !display_sync_for(interval).enabled() {
        return 0;
    }
    let divisor = interval_divisor(interval);
    clock_micro_hz.saturating_add(divisor / 2) / divisor
}

/// The pacing `interval` asks for on a `refresh_hz` mode under a `configured` ceiling.
///
/// `mode_hz` is the rate a fullscreen request names ([`requested_mode_rate`]).
/// It goes out only with vsync: `IMMEDIATE` presents as soon as a frame is
/// ready, so a rate there would change nothing and only queue a record.
/// `clock_micro_hz` is `present.clock`: an interval it clocks
/// ([`clock_rate_for`]) carries the clock's rate and neither the ceiling
/// nor the mode rate, which the clock replaces.
#[must_use]
pub const fn layer_pacing_for(
    interval: u32,
    refresh_hz: u32,
    configured: u32,
    mode_hz: u32,
    clock_micro_hz: u32,
) -> LayerPacing {
    let display_sync = display_sync_for(interval).enabled();
    let clock_micro_hz = clock_rate_for(interval, clock_micro_hz);
    if clock_micro_hz != 0 {
        return LayerPacing {
            display_sync,
            max_fps: 0,
            mode_hz: 0,
            clock_micro_hz,
        };
    }
    LayerPacing {
        display_sync,
        max_fps: effective_max_fps(interval, refresh_hz, configured),
        mode_hz: if display_sync { mode_hz } else { 0 },
        clock_micro_hz: 0,
    }
}

/// The pacing change a `Reset` leaves queued, given the pacing the layer holds.
///
/// `held` is the value the layer was last handed and `want` the value the
/// `Reset` resolved to. The answer is the whole queue rather than a delta:
/// `None` when the two agree, because the layer already paces the way the
/// guest asked for, so nothing has to go out and anything still queued is
/// dropped rather than written back as the value the layer never left.
#[must_use]
pub const fn queued_pacing(held: LayerPacing, want: LayerPacing) -> Option<LayerPacing> {
    if want.display_sync == held.display_sync
        && want.max_fps == held.max_fps
        && want.mode_hz == held.mode_hz
        && want.clock_micro_hz == held.clock_micro_hz
    {
        None
    } else {
        Some(want)
    }
}

/// Which capture marks frame `index` of a `total`-frame diagnostic run carries.
///
/// Returns `(start, stop)`: the first frame of the run starts the GPU
/// capture, the last one stops it, and a one-frame run does both. Frames
/// are numbered from 1; an index outside the run carries nothing.
#[must_use]
pub const fn capture_marks(index: u32, total: u32) -> (bool, bool) {
    if index == 0 || index > total {
        return (false, false);
    }
    (index == 1, index == total)
}

/// The capture marks a swapped-out frame hands to the frame replacing it.
///
/// A run ends with the frame the closing `Present` submits, so a swap that
/// does not present passes the run's stop to the continuation; left behind,
/// the encoder never sees it and the capture ends only with the process.
/// `submitted` says whether the outgoing frame still reaches the encoder,
/// which is what decides the start: a mid-frame flush keeps it with the piece
/// it sends, while a swap that drops its frame hands it on too, or the
/// capture never opens. Marks are `(start, stop)` as `capture_marks` returns
/// them, and the outgoing frame keeps whatever is not handed on.
#[must_use]
pub const fn carried_capture_marks(marks: (bool, bool), submitted: bool) -> (bool, bool) {
    let (start, stop) = marks;
    (start && !submitted, stop)
}

#[cfg(test)]
mod tests;
