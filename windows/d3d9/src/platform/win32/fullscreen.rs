//! Display mode and device-window management for a fullscreen device.
//!
//! A fullscreen `CreateDevice` activates the focus window, strips the window's
//! decoration and sizes it to the requested mode at the monitor's origin, sets
//! the display mode the game asked for through user32, as native D3D9 does,
//! and stretches the window over the monitor rect, which is now the mode's.
//! What it deliberately does **not** do is make the window topmost.
//!
//! The decoration goes before the mode-set. A mode change that leaves a
//! titled window larger than the screen has `AppKit` resize it, and Wine's
//! mac driver asks the window's thread about that resize from inside the
//! mode change, while win32u holds its display lock; a driver that reads a
//! display metric there waits on that lock forever (Wine bug 60968). `AppKit`
//! keeps only a titled window on the screen, so a borderless one is never
//! resized there.
//!
//! The mode-set is what keeps the game's coordinate spaces in agreement. A
//! game sizes its rendering and its mouse handling from the mode it picked;
//! with the mode set, the client rect, `GetSystemMetrics`, `GetCursorPos` and
//! every mouse message answer in that mode, so its clicks land where its UI
//! is drawn. (Until 2026-08 the back buffer honored the mode under a
//! monitor-sized window, which left the mouse in monitor space: Half-Life 2's
//! menu missed by the ratio of the two at every sub-native mode.)
//!
//! On Wine the mode-set is meant to be virtual. With `EmulateModeset` on
//! (`HKCU\Software\Wine\X11 Driver`, read by win32u whatever the driver, once
//! per process at start; the launcher and the test prefix set it), win32u
//! leaves the physical display alone, records the mode as the virtual
//! desktop, scales every window rect onto the physical monitor before the
//! driver sees it (uniformly and centred, so a mode of another aspect leaves
//! the client rect letterboxed) and maps the pointer back into the mode. The
//! `NSWindow` covers the screen in either case, and the menu bar and Dock
//! hide. The back buffer is the mode, and present scales it to the layer
//! (`MetalFX` when enlarging), the same resample `render.scale` rides. A
//! letterboxed client rect keeps winemac's black bars beside it; there the
//! unix side frames the metal view over the whole screen and present draws
//! the frame into the client rect with black around it, so the game's layer
//! is the only one on the screen and can go direct to the display
//! (`metal/letterbox.rs`). Without the key Wine's mac driver hands the
//! request to `CGDisplaySetDisplayMode` and the whole desktop switches
//! resolution, which is native behaviour but not what anyone wants on a Mac.
//!
//! The refresh rate a game names is set too, at the desktop's own size as at
//! any other ([`set_display_mode`]). Without `EmulateModeset` the display
//! then really runs at that rate, the unix side reads the panel's new rate,
//! and vsync paces at it. With the key win32u lists each size at 60 Hz and
//! at the display's own rate and records the rate without touching the
//! panel; the unix side then presents every Nth refresh when the panel's
//! rate is a whole multiple of the requested one. A rate user32 does not
//! list at a current size leaves the mode as it is, unless the session had
//! set a rate there; then, as when a `Reset` drops the rate, the registry
//! mode comes back at the desktop's size (elsewhere the mode stays).
//!
//! Only a settable mode is set, one in the list win32u validates against;
//! the adapter mode table in `direct3d9` is seeded from that list so the two
//! agree by construction, and games enumerate a bounded subset of it. A
//! request that is no display mode at all (native would reject it) follows
//! the client rect instead, and so does a maximized window, where the window
//! manager sizes the window; `render.scale` decides how many pixels are
//! rasterized in those cases, and on a screen scaled down to its panel
//! `render.panelFit` rasterizes a back buffer larger than the panel at the
//! panel's pixels, the desktop-size fullscreen mode included. A size user32
//! refuses anyway falls back to the monitor-covering window with the back
//! buffer at the request, mouse in monitor space, with a warning.
//!
//! The rest of the mode contract follows native: when a fullscreen device
//! loses focus or leaves fullscreen, [`restore_registry_mode`] puts the
//! user's desktop back, and a re-activation sets the mode and re-covers the
//! monitor again. A rate is restored only when the device set one: win32u
//! writes the registry mode when the value is absent and explorer rewrites it
//! from the current mode each time it starts the desktop, but neither follows
//! a host display change while the wineserver runs, so a rate the user
//! changed since then differs from the registry's without the device having
//! touched it. A `CDS_FULLSCREEN` mode-set is also undone by explorer when the
//! process exits, so a crash cannot strand the desktop in the game's mode.
//!
//! Activating the focus window follows native as well, at a fullscreen
//! create and at a `Reset` from windowed to fullscreen (see
//! [`activate_focus_window`]): it raises the window to the top of the windows
//! that are not topmost and makes it the foreground window. Beyond that the
//! z-order is left to the window manager. Raising the window to the topmost
//! level deadlocks Wine's mac driver: it re-derives the Cocoa window's level
//! and parent while holding winemac's per-window lock and hops to the main
//! thread to do it, so a focus event arriving meanwhile re-enters
//! `NtUserSetWindowPos` on another thread and both stall. See
//! `apply_fullscreen_window`.
//!
//! A device created with `D3DCREATE_NOWINDOWCHANGES` opts out of the window
//! half. The flag hands window management to the app, so the device leaves
//! the window's style, rect and visibility exactly as it found them, in
//! fullscreen as in windowed mode, and never re-covers the monitor behind
//! the app's back. The mode is still set and restored, and the focus window
//! still activated, as native D3D9 does under the flag.
//!
//! Only the primary display is driven, so a device whose window lives on a
//! secondary monitor is covered by the wrong rect. Matching the window's
//! current monitor is a follow-up.

use core::ffi::c_void;
use std::sync::{LazyLock, Mutex};

use log::{Level, debug, info, log, warn};
use mtld3d_core::{
    display_mode::{
        ModeRequest, ModeSetAttempt, ModeSetOutcome, RegistryRestore, effective_refresh, held_rate,
        mode_set_plan, registry_mode_current,
    },
    fullscreen_log::{LeaveReason, RectLabel, SessionMode, WindowPlacement},
    fullscreen_resize::REASSERTS_LOGGED_AT_INFO,
    window_pos::{
        SWP_FRAMECHANGED, SWP_HIDEWINDOW, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER,
        SWP_SHOWWINDOW,
    },
};
use rustc_hash::FxHashMap;

use super::{
    cursor::{current_thread_id, window_thread_id},
    window::client_size,
};
use crate::{device::LeaveKind, direct3d9::DisplayModeInfo};

/// Sub-target shared with the display-enumeration probes in `direct3d9`.
const LOG_TARGET: &str = "mtld3d::d3d9::display";

// ── Win32 FFI ──

/// Win32 `RECT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// Win32 `POINT`.
#[repr(C)]
struct Point {
    x: i32,
    y: i32,
}

/// Win32 `MONITORINFO`.
#[repr(C)]
struct MonitorInfo {
    cb_size: u32,
    rc_monitor: Rect,
    rc_work: Rect,
    dw_flags: u32,
}

/// `MONITORINFO`'s ABI size, which the API reads back out of `cb_size`.
const MONITOR_INFO_SIZE: u32 = 40;
const _: () = assert!(size_of::<MonitorInfo>() == MONITOR_INFO_SIZE as usize);

/// Win32 `DEVMODEW`, display-device shape (printer fields collapsed).
///
/// Every member is 2- or 4-byte, so the layout is identical on the i686 and
/// `x86_64` Win32 ABIs (no 8-byte members to shift alignment; see the
/// wire-invariant rule on out-param structs). The union in the C header
/// (`dmPosition` + orientation/fixed-output vs. the printer fields) is
/// declared as its display arm, which is what `EnumDisplaySettingsW` fills.
#[repr(C)]
struct DevModeW {
    device_name: [u16; 32],
    spec_version: u16,
    driver_version: u16,
    size: u16,
    driver_extra: u16,
    fields: u32,
    position_x: i32,
    position_y: i32,
    display_orientation: u32,
    display_fixed_output: u32,
    color: i16,
    duplex: i16,
    y_resolution: i16,
    tt_option: i16,
    collate: i16,
    form_name: [u16; 32],
    log_pixels: u16,
    bits_per_pel: u32,
    pels_width: u32,
    pels_height: u32,
    display_flags: u32,
    display_frequency: u32,
    icm_method: u32,
    icm_intent: u32,
    media_type: u32,
    dither_type: u32,
    reserved1: u32,
    reserved2: u32,
    panning_width: u32,
    panning_height: u32,
}

/// `DEVMODEW`'s ABI size, which the API reads back out of `size`.
const DEV_MODE_SIZE: u16 = 220;
const _: () = assert!(size_of::<DevModeW>() == DEV_MODE_SIZE as usize);

/// Win32 `D3DKMT_ESCAPE`.
#[repr(C)]
struct D3dkmtEscape {
    h_adapter: u32,
    h_device: u32,
    kind: u32,
    flags: u32,
    private_driver_data: *mut c_void,
    private_driver_data_size: u32,
    h_context: u32,
}

/// Wine's `D3DKMT_ESCAPE_SET_PRESENT_RECT_WINE`: the rect a fullscreen window presents to.
const D3DKMT_ESCAPE_SET_PRESENT_RECT_WINE: u32 = 0x8000_0001;

/// `RECT`'s ABI size, which the escape checks.
const RECT_SIZE: u32 = 16;
const _: () = assert!(size_of::<Rect>() == RECT_SIZE as usize);

/// `EnumDisplaySettingsW` mode selector for the current display mode.
const ENUM_CURRENT_SETTINGS: u32 = 0xFFFF_FFFF;
/// `EnumDisplaySettingsW` mode selector for the registry display mode.
const ENUM_REGISTRY_SETTINGS: u32 = 0xFFFF_FFFE;

/// `DEVMODEW.dmFields` bit: `dmBitsPerPel` is set.
const DM_BITSPERPEL: u32 = 0x0004_0000;
/// `DEVMODEW.dmFields` bit: `dmPelsWidth` is set.
const DM_PELSWIDTH: u32 = 0x0008_0000;
/// `DEVMODEW.dmFields` bit: `dmPelsHeight` is set.
const DM_PELSHEIGHT: u32 = 0x0010_0000;
/// `DEVMODEW.dmFields` bit: `dmDisplayFrequency` is set.
const DM_DISPLAYFREQUENCY: u32 = 0x0040_0000;
/// `ChangeDisplaySettingsW` flag: a temporary mode, not written to the registry.
const CDS_FULLSCREEN: u32 = 0x0000_0004;
/// `ChangeDisplaySettingsW` return value for a mode that was applied.
const DISP_CHANGE_SUCCESSFUL: i32 = 0;

/// Win32 `USER_DEFAULT_SCREEN_DPI`, the system DPI when none is configured.
const USER_DEFAULT_SCREEN_DPI: u32 = 96;
/// Win32 `DPI_AWARENESS_UNAWARE`, the awareness of a window user32 scales from 96 dpi.
const DPI_AWARENESS_UNAWARE: i32 = 0;

/// The mode-list ceiling for [`enumerate_display_modes`].
///
/// Wine's virtual list is a few dozen entries; a driver enumerating without
/// end is a bug this cap turns into a truncated list rather than a hang.
const MAX_ENUMERATED_MODES: u32 = 4096;

/// The display mode a `DEVMODEW` describes.
const fn display_mode_from_devmode(dm: &DevModeW) -> DisplayModeInfo {
    DisplayModeInfo {
        width: dm.pels_width,
        height: dm.pels_height,
        refresh_hz: dm.display_frequency,
        bits_per_pel: dm.bits_per_pel,
    }
}

/// A zeroed `DEVMODEW` with `size` set, ready for `EnumDisplaySettingsW`.
const fn empty_devmode() -> DevModeW {
    // SAFETY: `DevModeW` is all-integer POD, so the all-zero bit pattern is
    // a valid value.
    let mut dm: DevModeW = unsafe { core::mem::zeroed() };
    dm.size = DEV_MODE_SIZE;
    dm
}

/// One `EnumDisplaySettingsW` query on the primary display.
fn enum_display_settings(mode_num: u32, dm: &mut DevModeW) -> bool {
    // SAFETY: null device name selects the primary display; `dm` is a
    // writable `DEVMODEW` with `size` set per the API contract.
    unsafe { EnumDisplaySettingsW(core::ptr::null(), mode_num, dm) != 0 }
}

/// One `ChangeDisplaySettingsW` call on the primary display.
///
/// `None` applies the registry mode, per the API contract.
fn change_display_settings(mode: Option<&mut DevModeW>, flags: u32) -> i32 {
    let dm = mode.map_or(core::ptr::null_mut(), |dm| &raw mut *dm);
    // SAFETY: `dm` is null or an owned `DEVMODEW` with `size` set; user32
    // reads it and writes nothing back.
    unsafe { ChangeDisplaySettingsW(dm, flags) }
}

/// The current or registry display mode of the primary display.
///
/// `mode_num` is `ENUM_CURRENT_SETTINGS` / `ENUM_REGISTRY_SETTINGS`.
fn query_display_mode(mode_num: u32) -> Option<DisplayModeInfo> {
    let mut dm = empty_devmode();
    let ok = enum_display_settings(mode_num, &mut dm);
    if !ok || dm.pels_width == 0 || dm.pels_height == 0 {
        warn!(
            target: LOG_TARGET,
            "EnumDisplaySettingsW({mode_num:#x}) failed (ok={ok}, {}x{})",
            dm.pels_width,
            dm.pels_height
        );
        return None;
    }
    Some(display_mode_from_devmode(&dm))
}

/// The primary display's current mode in the Win32 coordinate space.
///
/// This is the same view win32u validates `ChangeDisplaySettingsW` against
/// and derives `GetMonitorInfoW` from, so callers deriving D3D9 display
/// geometry from it agree with the window-management side by construction;
/// reading `NSScreen` instead gave a second source of truth that disagreed
/// on displays where the two scale differently (a CI runner's virtual
/// display reports 2048x1536 through Win32 but 1024x768 through `NSScreen`).
pub fn current_display_mode() -> Option<DisplayModeInfo> {
    query_display_mode(ENUM_CURRENT_SETTINGS)
}

/// Every display mode the primary display enumerates, in Win32's order.
///
/// The list win32u validates `ChangeDisplaySettingsW` against, so a mode
/// taken from here is one a fullscreen device can set. Under Wine's
/// `EmulateModeset` it is a fixed bank of common sizes plus the display's own
/// modes, at every depth Win32 offers; the caller dedupes.
pub fn enumerate_display_modes() -> Vec<DisplayModeInfo> {
    let mut modes = Vec::new();
    let mut dm = empty_devmode();
    for mode_num in 0..MAX_ENUMERATED_MODES {
        if !enum_display_settings(mode_num, &mut dm) {
            return modes;
        }
        modes.push(display_mode_from_devmode(&dm));
    }
    warn!(
        target: LOG_TARGET,
        "EnumDisplaySettingsW enumerated {MAX_ENUMERATED_MODES} modes without ending; list truncated"
    );
    modes
}

/// The system DPI win32u scales each monitor by.
///
/// `GetSystemDpiForProcess` answers it whatever the process's DPI awareness,
/// and it is the value Wine's display drivers give win32u for every display
/// source; `GetDpiForSystem` answers 96 to a DPI-unaware process instead. A
/// query that answers 0 is taken as the Windows default of 96, with a
/// warning.
pub fn system_dpi() -> u32 {
    // SAFETY: `GetCurrentProcess` takes no arguments and returns the
    // current-process pseudo-handle.
    let process = unsafe { super::GetCurrentProcess() };
    // SAFETY: `process` is the current-process pseudo-handle, the one
    // process the call answers for.
    let dpi = unsafe { GetSystemDpiForProcess(process) };
    if dpi == 0 {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "GetSystemDpiForProcess answered 0; the DPI check assumes \
             {USER_DEFAULT_SCREEN_DPI} dpi"
        );
        return USER_DEFAULT_SCREEN_DPI;
    }
    dpi
}

/// Warn once when user32 scales `hwnd` by a system DPI other than 96.
///
/// A window keeps the DPI awareness of the thread that created it. For a
/// DPI-unaware one user32 answers the window's rects and its mouse
/// coordinates scaled by 96 over the system DPI, while `EnumDisplaySettingsW`
/// and with it the adapter mode table and a fullscreen back buffer stay in
/// physical pixels. The two spaces then disagree by that ratio and the device
/// cannot bring them together, because the window exists before the device
/// does; the line names the registry value that makes the process DPI-aware.
///
/// The mode table is left in physical pixels on purpose. `EnumDisplaySettingsW`
/// does not take part in DPI virtualization on Windows either, so physical
/// modes are what a DPI-unaware process is given there too, and a mode list
/// scaled to the window's space would be one no Windows reports. The layer
/// therefore warns and changes nothing.
///
/// Only a fullscreen device calls this. A windowed back buffer follows the
/// request or the client rect, which share the scaled space with the mouse,
/// so nothing disagrees there and the frame is only enlarged.
///
/// [`system_dpi`] is compared rather than `GetDpiForWindow`, which answers 96
/// for a DPI-unaware window whatever the system DPI and so cannot tell a
/// scaled window from an unscaled one.
pub fn warn_if_dpi_scaled(hwnd: *mut c_void) {
    // SAFETY: `GetWindowDpiAwarenessContext` accepts any HWND and only reads
    // the window's record; a null or dead handle answers a null context.
    let context = unsafe { GetWindowDpiAwarenessContext(hwnd) };
    // SAFETY: `GetAwarenessFromDpiAwarenessContext` takes the context by
    // value and dereferences nothing; one it does not know, null included,
    // answers `DPI_AWARENESS_INVALID`.
    let awareness = unsafe { GetAwarenessFromDpiAwarenessContext(context) };
    // An invalid awareness comes from a null or dead window and passes
    // silently here. `window::client_size` warns about the dead one; a null
    // window is the caller's own case and is silent there too.
    if awareness != DPI_AWARENESS_UNAWARE {
        return;
    }
    let dpi = system_dpi();
    if dpi == USER_DEFAULT_SCREEN_DPI {
        return;
    }
    mtld3d_shared::log_once_warn!(
        target: LOG_TARGET,
        "display: the game window is DPI-unaware and the desktop runs at {dpi} dpi, so Wine \
         scales the window's size and mouse coordinates by {USER_DEFAULT_SCREEN_DPI}/{dpi} while \
         display modes and the back buffer stay in physical pixels; the game lays out its UI \
         for a smaller screen than it renders to and its clicks miss the pointer; set the \
         executable's file name, or the key's default value for every program, to \
         \"~ HIGHDPIAWARE\" under \
         HKCU\\Software\\Microsoft\\Windows NT\\CurrentVersion\\AppCompatFlags\\Layers, then \
         restart the game"
    );
}

/// Set `request` as the primary display's mode, saying what happened.
///
/// Compare-first: a mode whose size is current, at the requested rate or at
/// any when the request names none, is left alone, which keeps a fullscreen
/// `Reset` at the same mode and a re-activation free of a `WM_DISPLAYCHANGE`
/// broadcast. A request at the current size that names another rate asks for
/// that rate alone ([`mode_set_plan`]). Each attempt is a `CDS_FULLSCREEN`
/// change (temporary, so the registry mode stays the desktop's for
/// [`restore_registry_mode`]), logged at info before the call
/// ([`ModeSetAttempt`]) so a mode-set that never returns still names its
/// mode. A refused size is warned about once and the caller keeps the
/// monitor-covering window as the fallback; a refused rate leaves a mode of
/// the right size in place and is noted once. `held` is the session's mode
/// before this request: a rate it set at the registry mode's size that the
/// request drops or user32 refuses is undone by restoring the registry mode.
/// The caller names the outcome in its transition line.
fn set_display_mode(request: ModeRequest, held: Option<ModeRequest>) -> ModeSetOutcome {
    let current = query_display_mode(ENUM_CURRENT_SETTINGS);
    let registry = query_display_mode(ENUM_REGISTRY_SETTINGS);
    let was = current.map_or(UNREAD_MODE, reported_mode);
    let plan = mode_set_plan(
        request,
        current.map(|mode| ((mode.width, mode.height), mode.refresh_hz)),
        held,
        registry.map(|mode| ((mode.width, mode.height), mode.refresh_hz)),
    );
    let request = plan.request();
    let mut ret = DISP_CHANGE_SUCCESSFUL;
    for attempt in plan.attempts() {
        let mut dm = empty_devmode();
        dm.fields = DM_PELSWIDTH | DM_PELSHEIGHT | DM_BITSPERPEL;
        dm.pels_width = attempt.width;
        dm.pels_height = attempt.height;
        dm.bits_per_pel = 32;
        if attempt.refresh_hz != 0 {
            dm.fields |= DM_DISPLAYFREQUENCY;
            dm.display_frequency = attempt.refresh_hz;
        }
        info!(target: LOG_TARGET, "{}", ModeSetAttempt::fullscreen(attempt, was));
        ret = change_display_settings(Some(&mut dm), CDS_FULLSCREEN);
        if ret == DISP_CHANGE_SUCCESSFUL {
            return ModeSetOutcome::Changed {
                requested: request,
                set: attempt,
                was,
            };
        }
        debug!(
            target: LOG_TARGET,
            "ChangeDisplaySettingsW({}x{}@{}Hz, CDS_FULLSCREEN) returned {ret}",
            attempt.width, attempt.height, attempt.refresh_hz,
        );
    }
    let (ended, restore_failed) = if plan.restores_registry() {
        let restore = restore_registry_mode(true);
        log!(
            target: LOG_TARGET,
            if restore.failed() { Level::Warn } else { Level::Debug },
            "undoing the rate this device set: {restore}",
        );
        let ended = query_display_mode(ENUM_CURRENT_SETTINGS).map_or(UNREAD_MODE, reported_mode);
        (ended, restore.failed())
    } else {
        (was, false)
    };
    let outcome = plan.fallback(ended, restore_failed);
    match outcome {
        ModeSetOutcome::RateRefused { .. } => mtld3d_shared::log_once_info!(
            target: LOG_TARGET,
            "display: the game asks for {} Hz at {}x{} and user32 lists no such rate at this \
             size (ret={ret}), so the display runs at {} Hz; with Wine's EmulateModeset on, Wine \
             lists each size at 60 Hz and at the display's own rate only",
            request.refresh_hz, request.width, request.height, ended.refresh_hz,
        ),
        ModeSetOutcome::Refused(_) => mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "ChangeDisplaySettingsW({}x{}) failed (ret={ret}); the window covers the monitor \
             instead and present scales the frame, so mouse coordinates stay in monitor space",
            request.width, request.height,
        ),
        _ => {}
    }
    outcome
}

/// A mode user32 reported, as a transition line names it, its rate 0 when user32 has none.
const fn reported_mode(mode: DisplayModeInfo) -> ModeRequest {
    ModeRequest {
        width: mode.width,
        height: mode.height,
        refresh_hz: effective_refresh(mode.refresh_hz, 0),
    }
}

/// The mode a transition line names when user32 could not report one.
const UNREAD_MODE: ModeRequest = ModeRequest {
    width: 0,
    height: 0,
    refresh_hz: 0,
};

/// Set the session's mode for `requested`, or nothing when it names no settable mode.
///
/// `held` is the mode the session held before, [`set_display_mode`]'s.
fn set_requested_mode(requested: Option<ModeRequest>, held: Option<ModeRequest>) -> ModeSetOutcome {
    requested.map_or(ModeSetOutcome::NoMode, |request| {
        set_display_mode(request, held)
    })
}

/// Put the desktop back to the registry display mode when it differs.
///
/// The D3D9 contract restores the registry mode when a fullscreen device
/// loses focus (app deactivation) and when it leaves fullscreen (windowed
/// `Reset`, final release), whether the device set the mode or the app did
/// through user32. A windowed device never triggers this. The compare-first
/// guard keeps the nothing-changed case free of a spurious
/// `WM_DISPLAYCHANGE` broadcast. The rate is compared only with
/// `session_rate`, when the session holds a rate this device set
/// ([`held_rate`]): a device that set a rate alone at the desktop's size puts
/// the desktop's rate back, and a session that set none leaves a rate the
/// user chose alone. Compared, a rate either view reports as 0 or 1 is
/// unknown and leaves the size to decide ([`registry_mode_current`]). The
/// call is logged at info before it is made ([`ModeSetAttempt`]); the caller
/// names the outcome in its own line, which says why the mode went back.
fn restore_registry_mode(session_rate: bool) -> RegistryRestore {
    let Some(cur) = query_display_mode(ENUM_CURRENT_SETTINGS) else {
        return RegistryRestore::Unreadable;
    };
    let Some(reg) = query_display_mode(ENUM_REGISTRY_SETTINGS) else {
        return RegistryRestore::Unreadable;
    };
    if registry_mode_current(
        ((cur.width, cur.height), cur.refresh_hz),
        ((reg.width, reg.height), reg.refresh_hz),
        session_rate,
    ) {
        return RegistryRestore::AlreadyCurrent(reported_mode(reg));
    }
    let (was, registry) = (reported_mode(cur), reported_mode(reg));
    info!(target: LOG_TARGET, "{}", ModeSetAttempt::registry(registry, was));
    let ret = change_display_settings(None, 0);
    if ret == DISP_CHANGE_SUCCESSFUL {
        RegistryRestore::Restored { registry, was }
    } else {
        RegistryRestore::Failed { registry, was, ret }
    }
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn D3DKMTEscape(desc: *const D3dkmtEscape) -> i32;
}

#[link(name = "user32")]
unsafe extern "system" {
    fn ChangeDisplaySettingsW(dev_mode: *mut DevModeW, flags: u32) -> i32;
    fn EnumDisplaySettingsW(device_name: *const u16, mode_num: u32, dev_mode: *mut DevModeW)
    -> i32;
    fn GetAwarenessFromDpiAwarenessContext(context: *mut c_void) -> i32;
    fn GetMonitorInfoW(monitor: *mut c_void, info: *mut MonitorInfo) -> i32;
    fn GetSystemDpiForProcess(process: *mut c_void) -> u32;
    fn GetWindowDpiAwarenessContext(hwnd: *mut c_void) -> *mut c_void;
    fn GetWindowLongW(hwnd: *mut c_void, index: i32) -> i32;
    fn GetWindowRect(hwnd: *mut c_void, rect: *mut Rect) -> i32;
    fn IsIconic(hwnd: *mut c_void) -> i32;
    fn IsWindow(hwnd: *mut c_void) -> i32;
    fn IsZoomed(hwnd: *mut c_void) -> i32;
    fn MonitorFromPoint(point: Point, flags: u32) -> *mut c_void;
    fn SetWindowPos(
        hwnd: *mut c_void,
        insert_after: *mut c_void,
        x: i32,
        y: i32,
        cx: i32,
        cy: i32,
        flags: u32,
    ) -> i32;
}

// Win32 LONG is 32-bit; the `*WindowLongPtr*` calls only exist on 64-bit
// Windows, while 32-bit user32 exports `SetWindowLongW`, `SetWindowLongA`,
// `GetWindowLongW` and `GetWindowLongA` (the header is a #define alias).
// Declare one Rust-side `*WindowLongPtr*` symbol per arch and route the
// 32-bit ones through `#[link_name]` so the call sites stay uniform. Window
// styles ride the same `Set` entry point: they are 32-bit values either way,
// and both Windows and Wine truncate. They are read through `GetWindowLongW`,
// which answers the 32-bit `GWL_*` longs on both arches; on 32-bit the
// pointer-sized Unicode read goes through it too, so it is declared once.
#[cfg(target_pointer_width = "64")]
#[link(name = "user32")]
unsafe extern "system" {
    fn SetWindowLongPtrW(hwnd: *mut c_void, index: i32, new_long: isize) -> isize;
    fn SetWindowLongPtrA(hwnd: *mut c_void, index: i32, new_long: isize) -> isize;
    fn GetWindowLongPtrW(hwnd: *mut c_void, index: i32) -> isize;
    fn GetWindowLongPtrA(hwnd: *mut c_void, index: i32) -> isize;
}

#[cfg(target_pointer_width = "32")]
#[link(name = "user32")]
unsafe extern "system" {
    #[link_name = "SetWindowLongW"]
    fn SetWindowLongPtrW(hwnd: *mut c_void, index: i32, new_long: isize) -> isize;
    #[link_name = "SetWindowLongA"]
    fn SetWindowLongPtrA(hwnd: *mut c_void, index: i32, new_long: isize) -> isize;
    #[link_name = "GetWindowLongA"]
    fn GetWindowLongPtrA(hwnd: *mut c_void, index: i32) -> isize;
}

/// Set one of a window's `GWL_*` / `GWLP_*` longs through the Unicode call; returns the old one.
///
/// # Safety
///
/// For `GWLP_WNDPROC`, `new` must be a window procedure user32 may call on
/// the window's thread for as long as it stays the window's procedure: the
/// address of an `extern "system"` function with the `WNDPROC` signature, or
/// a value a `GetWindowLong(Ptr)` or `SetWindowLong(Ptr)` call returned for a
/// procedure. Any other index takes any value.
pub(super) unsafe fn set_window_long_ptr(hwnd: *mut c_void, index: i32, new: isize) -> isize {
    // SAFETY: SetWindowLongPtrW (or SetWindowLongW on 32-bit) accepts any
    // HWND and isize and returns the previous value; the caller vouches for a
    // procedure it installs.
    unsafe { SetWindowLongPtrW(hwnd, index, new) }
}

/// [`set_window_long_ptr`] through the ANSI call, which installs a procedure as an ANSI one.
///
/// # Safety
///
/// As for [`set_window_long_ptr`].
pub(super) unsafe fn set_window_long_ptr_a(hwnd: *mut c_void, index: i32, new: isize) -> isize {
    // SAFETY: SetWindowLongPtrA (or SetWindowLongA on 32-bit) accepts any
    // HWND and isize and returns the previous value; the caller vouches for a
    // procedure it installs.
    unsafe { SetWindowLongPtrA(hwnd, index, new) }
}

/// One of a window's `GWLP_*` longs, read through the Unicode call; 0 for no window.
///
/// A procedure of the other kind reads back as a handle, not as its address.
/// On 32-bit the read is [`window_long`]'s `GetWindowLongW`, whose LONG is
/// pointer-sized there.
///
/// # Panics
///
/// Never: a 32-bit LONG fits a 32-bit `isize`.
pub(super) fn window_long_ptr(hwnd: *mut c_void, index: i32) -> isize {
    #[cfg(target_pointer_width = "64")]
    {
        // SAFETY: GetWindowLongPtrW accepts any HWND and index, sends no
        // message, and answers 0 for an invalid window.
        unsafe { GetWindowLongPtrW(hwnd, index) }
    }
    #[cfg(target_pointer_width = "32")]
    {
        isize::try_from(window_long(hwnd, index).cast_signed()).expect("a LONG fits isize")
    }
}

/// [`window_long_ptr`] through the ANSI call.
pub(super) fn window_long_ptr_a(hwnd: *mut c_void, index: i32) -> isize {
    // SAFETY: GetWindowLongPtrA (or GetWindowLongA on 32-bit) accepts any
    // HWND and index, sends no message, and answers 0 for an invalid window.
    unsafe { GetWindowLongPtrA(hwnd, index) }
}

// ── Constants ──

const GWL_STYLE: i32 = -16;
const GWL_EXSTYLE: i32 = -20;

const WS_POPUP: u32 = 0x8000_0000;
const WS_CHILD: u32 = 0x4000_0000;
const WS_SYSMENU: u32 = 0x0008_0000;
const WS_CAPTION: u32 = 0x00C0_0000;
const WS_THICKFRAME: u32 = 0x0004_0000;
const WS_VISIBLE: u32 = 0x1000_0000;
const WS_EX_TOPMOST: u32 = 0x0000_0008;
const WS_EX_WINDOWEDGE: u32 = 0x0000_0100;
const WS_EX_CLIENTEDGE: u32 = 0x0000_0200;

const MONITOR_DEFAULTTOPRIMARY: u32 = 0x0000_0001;

// ── Safe wrappers ──
//
// One wrapper per Win32 entry point so call sites stay unsafe-free, per
// CONVENTIONS.md §13 "Don't sprinkle — concentrate".

/// The primary display's `HMONITOR`.
///
/// Resolved from the desktop origin, which is the primary monitor by
/// definition, with the primary as the fallback if (0, 0) is somehow
/// uncovered. Every rect this module works with has to come from the same
/// monitor, so they all resolve through here.
pub fn primary_monitor() -> *mut c_void {
    // SAFETY: MonitorFromPoint takes a POINT by value plus a flags DWORD and
    // returns an HMONITOR; the arguments are plain scalars.
    unsafe { MonitorFromPoint(Point { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY) }
}

/// The primary monitor's rect in virtual-desktop coordinates.
///
/// This is the rect a fullscreen device's window is stretched over. While a
/// display mode is set it is that mode's rect, which win32u maps onto the
/// physical monitor; between mode-sets it is the desktop's.
fn primary_monitor_rect() -> Option<Rect> {
    let monitor = primary_monitor();
    let mut info = MonitorInfo {
        cb_size: MONITOR_INFO_SIZE,
        rc_monitor: Rect::EMPTY,
        rc_work: Rect::EMPTY,
        dw_flags: 0,
    };
    // SAFETY: `monitor` is a live HMONITOR and `info` is an owned local with
    // `cb_size` set, which is what GetMonitorInfoW validates.
    let ok = unsafe { GetMonitorInfoW(monitor, &raw mut info) };
    (ok != 0).then_some(info.rc_monitor)
}

fn window_long(hwnd: *mut c_void, index: i32) -> u32 {
    // SAFETY: GetWindowLongW accepts any HWND and a documented index;
    // returns 0 for an invalid window.
    unsafe { GetWindowLongW(hwnd, index) }.cast_unsigned()
}

fn set_window_long(hwnd: *mut c_void, index: i32, value: u32) {
    assert!(
        index == GWL_STYLE || index == GWL_EXSTYLE,
        "set_window_long writes a window style"
    );
    let long = isize::try_from(value.cast_signed()).expect("Win32 LONG fits isize");
    // SAFETY: the index is a style, checked above, never `GWLP_WNDPROC`, so
    // any value is accepted.
    unsafe { set_window_long_ptr(hwnd, index, long) };
}

fn window_rect(hwnd: *mut c_void) -> Option<Rect> {
    let mut rect = Rect::EMPTY;
    // SAFETY: GetWindowRect accepts any HWND and writes a RECT through the
    // out pointer, which is an owned local. A bad HWND yields a zero return.
    let ok = unsafe { GetWindowRect(hwnd, &raw mut rect) };
    (ok != 0).then_some(rect)
}

/// One `SetWindowPos` call, `true` when user32 accepted it.
fn set_window_pos(hwnd: *mut c_void, insert_after: *mut c_void, rect: Rect, flags: u32) -> bool {
    // SAFETY: SetWindowPos accepts any HWND plus a z-order pseudo-handle and
    // an arbitrary rect; failure is a window-manager concern, not a
    // memory-safety one.
    unsafe {
        SetWindowPos(
            hwnd,
            insert_after,
            rect.left,
            rect.top,
            rect.width(),
            rect.height(),
            flags,
        ) != 0
    }
}

/// Tell Wine that `hwnd` presents to `rect`, whatever rect the application gives it.
///
/// win32u then keeps the window over its monitor and on the screen when the
/// application moves it elsewhere, and clips the cursor to the rect when the
/// application asks for an empty clip. [`Rect::EMPTY`] ends it. The window's
/// Win32 rect stays the application's, no message is sent, and the next
/// `SetWindowPos` applies it. Wine knows the escape from version 11 on; an
/// older one refuses it, and there [`reassert_cover`] alone brings the window
/// back.
///
/// # Panics
///
/// Never: the window handle is masked to the 32 bits a handle has.
fn set_present_rect(hwnd: *mut c_void, mut rect: Rect) {
    let handle = hwnd as usize as u64 & u64::from(u32::MAX);
    let escape = D3dkmtEscape {
        h_adapter: 0,
        h_device: 0,
        kind: D3DKMT_ESCAPE_SET_PRESENT_RECT_WINE,
        flags: 0,
        private_driver_data: (&raw mut rect).cast::<c_void>(),
        private_driver_data_size: RECT_SIZE,
        h_context: u32::try_from(handle).expect("masked to 32 bits"),
    };
    // SAFETY: `escape` is a live, aligned `D3DKMT_ESCAPE` whose data pointer
    // names `rect`, an owned local of the size it states, for the call. The
    // handle is only looked up.
    let status = unsafe { D3DKMTEscape(&raw const escape) };
    if status != 0 {
        mtld3d_shared::log_once_info!(
            target: LOG_TARGET,
            "Wine took no present rect for window {hwnd:p} (status {status:#x}); a window the \
             game moves off the screen comes back once its messages are processed",
        );
    }
}

/// Whether `hwnd` names a live window; sends the window no message.
pub(super) fn is_window(hwnd: *mut c_void) -> bool {
    // SAFETY: IsWindow accepts any pointer-shaped handle, valid or not —
    // that is the entire point of the call.
    unsafe { IsWindow(hwnd) != 0 }
}

/// `true` when `hwnd` is maximized (`WS_MAXIMIZE`).
///
/// A maximized window is sized by the window manager, not the game, so it is
/// the one windowed case where the back buffer follows the client rect and
/// the requested resolution is ignored.
pub fn is_maximized(hwnd: *mut c_void) -> bool {
    // SAFETY: IsZoomed accepts any HWND and returns zero for one that is not
    // a window.
    unsafe { IsZoomed(hwnd) != 0 }
}

/// `true` when `hwnd` is minimised (`WS_MINIMIZE`).
fn is_minimised(hwnd: *mut c_void) -> bool {
    // SAFETY: IsIconic accepts any HWND and returns zero for one that is not
    // a window.
    unsafe { IsIconic(hwnd) != 0 }
}

// ── Geometry helpers ──

impl Rect {
    /// The zero rect, used for out-params and for a window whose rect is unknown.
    pub const EMPTY: Self = Self {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };

    /// Width in pixels, saturating so an inverted rect yields zero.
    pub const fn width(&self) -> i32 {
        self.right.saturating_sub(self.left)
    }

    /// Height in pixels, saturating so an inverted rect yields zero.
    pub const fn height(&self) -> i32 {
        self.bottom.saturating_sub(self.top)
    }

    /// Whether `other` has the same four edges.
    const fn same_as(&self, other: &Self) -> bool {
        self.left == other.left
            && self.top == other.top
            && self.right == other.right
            && self.bottom == other.bottom
    }

    /// The rect as a log line names it.
    const fn label(&self) -> RectLabel {
        RectLabel::new(self.left, self.top, self.right, self.bottom)
    }
}

// ── Re-entrancy latch ──

/// Nesting depth of mtld3d-driven moves, per window (`HWND` as `usize`).
///
/// Every `SetWindowPos` below bounces a synchronous `WM_SIZE` back through the
/// cursor subclass, which would otherwise rebuild the device's back buffer
/// from inside our own window management.
///
/// It is keyed by the window rather than by the device because the message is
/// delivered to whichever device is subclassed on that window, and that is not
/// necessarily the device performing the move: a second `CreateDevice` on a
/// window that already has one moves the window before its own device exists,
/// so the bounce lands on the *first* device. A per-device flag cannot see
/// that, and the stale device would rebuild its resources re-entrantly.
///
/// It is not one process-wide count either: a move of one window says nothing
/// about the messages another window receives meanwhile, and a device on
/// another thread that is being retargeted while this one enters fullscreen
/// has to keep answering the `WM_SIZE` and `WM_SETCURSOR` its own window gets,
/// which a process-wide latch would send to the default procedure.
///
/// A count per window, not a flag: leaving and re-entering fullscreen for a
/// retarget nests, and a plain flag would clear on the inner exit. An entry
/// exists exactly while a move of its window is in flight.
static DRIVING_WINDOWS: LazyLock<Mutex<FxHashMap<usize, u32>>> =
    LazyLock::new(|| Mutex::new(FxHashMap::default()));

/// `true` while an mtld3d move of `hwnd` is in flight.
///
/// Read by the cursor subclass to skip the auto-resize for a `WM_SIZE` we
/// caused ourselves on that window.
pub(super) fn driving_window(hwnd: *mut c_void) -> bool {
    DRIVING_WINDOWS
        .lock()
        .expect("driving-windows mutex poisoned")
        .contains_key(&(hwnd as usize))
}

/// Holds the [`DRIVING_WINDOWS`] count of one window raised for the duration of its move.
struct DrivingGuard {
    hwnd: usize,
}

impl DrivingGuard {
    fn new(hwnd: *mut c_void) -> Self {
        let hwnd = hwnd as usize;
        *DRIVING_WINDOWS
            .lock()
            .expect("driving-windows mutex poisoned")
            .entry(hwnd)
            .or_insert(0) += 1;
        Self { hwnd }
    }
}

impl Drop for DrivingGuard {
    fn drop(&mut self) {
        let mut driving = DRIVING_WINDOWS
            .lock()
            .expect("driving-windows mutex poisoned");
        if let Some(depth) = driving.get_mut(&self.hwnd) {
            *depth -= 1;
            if *depth == 0 {
                driving.remove(&self.hwnd);
            }
        }
    }
}

// ── Moves during an extended leave ──

/// What a window's own procedure did while an extended device's leave restored the mode.
#[derive(Default)]
struct LeaveWatch {
    /// How many calls into the application's procedure for the window are on the stack.
    app_calls: u32,
    /// Whether the window moved or resized inside one of those calls.
    app_moved: bool,
}

/// The extended leaves in flight, per window (`HWND` as `usize`).
///
/// Read by the cursor subclass, which is the one place that sees a window's
/// messages and knows whether a move happened inside the application's own
/// procedure, as it does when a game answers the mode restore's
/// `WM_DISPLAYCHANGE` by moving its window. It is keyed by the window for the
/// reason [`DRIVING_WINDOWS`] is: the subclass that sees the messages belongs
/// to whichever device is subclassed on the window, not necessarily the one
/// leaving. And it is a static because the leave runs inside the device it
/// would otherwise live on, while that device's subclass re-enters on the same
/// thread. An entry exists exactly while an extended leave of its window
/// restores the display mode.
static LEAVE_WATCHES: LazyLock<Mutex<FxHashMap<usize, LeaveWatch>>> =
    LazyLock::new(|| Mutex::new(FxHashMap::default()));

/// Holds the [`LEAVE_WATCHES`] entry of one window for the span of a mode restore.
struct LeaveWatchGuard {
    hwnd: usize,
}

impl LeaveWatchGuard {
    fn new(hwnd: *mut c_void) -> Self {
        let hwnd = hwnd as usize;
        LEAVE_WATCHES
            .lock()
            .expect("leave-watches mutex poisoned")
            .insert(hwnd, LeaveWatch::default());
        Self { hwnd }
    }

    /// Whether the application's own procedure moved or resized the window so far.
    fn app_moved(&self) -> bool {
        LEAVE_WATCHES
            .lock()
            .expect("leave-watches mutex poisoned")
            .get(&self.hwnd)
            .is_some_and(|watch| watch.app_moved)
    }
}

impl Drop for LeaveWatchGuard {
    fn drop(&mut self) {
        LEAVE_WATCHES
            .lock()
            .expect("leave-watches mutex poisoned")
            .remove(&self.hwnd);
    }
}

/// Counts one call into the application's procedure for a watched window while it lives.
pub(super) struct AppProcedureCall {
    hwnd: usize,
}

/// Mark a call into the application's procedure for `hwnd`, if an extended leave watches it.
///
/// The cursor subclass holds the returned value across its call to the
/// procedure it replaced, so a move the procedure makes is told apart from
/// one the driver applies while the thread waits.
pub(super) fn app_procedure_call(hwnd: *mut c_void) -> Option<AppProcedureCall> {
    let hwnd = hwnd as usize;
    LEAVE_WATCHES
        .lock()
        .expect("leave-watches mutex poisoned")
        .get_mut(&hwnd)?
        .app_calls += 1;
    Some(AppProcedureCall { hwnd })
}

impl Drop for AppProcedureCall {
    fn drop(&mut self) {
        if let Some(watch) = LEAVE_WATCHES
            .lock()
            .expect("leave-watches mutex poisoned")
            .get_mut(&self.hwnd)
        {
            watch.app_calls = watch.app_calls.saturating_sub(1);
        }
    }
}

/// Note a `WM_WINDOWPOSCHANGED` of `hwnd` whose `WINDOWPOS` carries `flags`.
///
/// A move or resize that arrives while the application's procedure for the
/// window is running is the application's own, and an extended leave keeps
/// it. Any other is the driver's or another thread's. A driver move the
/// thread applies while that procedure is itself waiting counts as the
/// application's, so the leave keeps it, as it kept every move before.
pub(super) fn note_window_pos_changed(hwnd: *mut c_void, flags: u32) {
    if flags & (SWP_NOMOVE | SWP_NOSIZE) == SWP_NOMOVE | SWP_NOSIZE {
        return;
    }
    if let Some(watch) = LEAVE_WATCHES
        .lock()
        .expect("leave-watches mutex poisoned")
        .get_mut(&(hwnd as usize))
        && watch.app_calls > 0
    {
        watch.app_moved = true;
    }
}

// ── Fullscreen state ──

/// Window state saved before the device took its window fullscreen.
///
/// Held by the device for the lifetime of the fullscreen mode so [`leave`]
/// can put the window back exactly as the game left it. The `HWND` travels
/// with it: a `Reset` may hand the device a different window, and the one to
/// restore is the one the session is on, the window the device presents into.
pub struct SavedWindow {
    hwnd: *mut c_void,
    style: u32,
    exstyle: u32,
    /// The pre-fullscreen window rect, in the desktop mode's coordinates.
    ///
    /// Captured before the mode-set and restored after the registry mode is
    /// back, so both ends of the round trip are in the same space.
    rect: Rect,
    /// Ping-pong guard for [`reassert_cover`], one per fullscreen session.
    guard: mtld3d_core::fullscreen_resize::ExternalResizeGuard,
    /// The display mode this session set, re-asserted on activation.
    ///
    /// `None` when the request was no settable mode, or when user32 refused
    /// it and the device fell back to the monitor-covering window. It carries
    /// a rate only when this device set that rate; a rate the display ran at
    /// already, a rate user32 refused and a rate undone leave the size at any
    /// rate ([`ModeSetOutcome::held_after`]), so the registry restore then
    /// compares the size alone ([`held_rate`]). An undo user32 refused keeps
    /// the rate, so the next restore tries again.
    mode: Option<ModeRequest>,
    /// `false` under `D3DCREATE_NOWINDOWCHANGES`: the window is the app's.
    manage_window: bool,
}

impl SavedWindow {
    /// The window this state was captured from.
    pub const fn window(&self) -> *mut c_void {
        self.hwnd
    }
}

/// The display mode `saved` holds, `None` when its session set none.
pub const fn held_mode(saved: &SavedWindow) -> Option<ModeRequest> {
    saved.mode
}

/// `true` when the app asked the device to keep its hands off the window.
///
/// `D3DCREATE_NOWINDOWCHANGES` makes window management the app's job, so a
/// fullscreen device neither styles, moves, shows nor hides the window it
/// presents into, and never re-covers the monitor behind the app's back. The
/// note is logged once because a fullscreen device whose window stays small
/// and decorated looks like a defect from the outside.
fn window_changes_suppressed(saved: &SavedWindow) -> bool {
    if saved.manage_window {
        return false;
    }
    mtld3d_shared::log_once_info!(
        target: LOG_TARGET,
        "D3DCREATE_NOWINDOWCHANGES: the device window keeps its style, rect and visibility",
    );
    true
}

/// `SetWindowPos`'s `HWND_TOP`: the top of the windows that are not topmost.
const HWND_TOP: *mut c_void = core::ptr::null_mut();

/// Activate `focus`, the window whose focus a device going fullscreen takes.
///
/// D3D9 activates the focus window when a device goes fullscreen, at a
/// fullscreen `CreateDevice` and at a `Reset` from windowed to fullscreen,
/// whatever the window's visibility and whether or not the device manages the
/// window: one `SetWindowPos` to `HWND_TOP` without `SWP_NOACTIVATE`, which
/// makes it the foreground, active and focus window and sends its procedure
/// `WM_ACTIVATE` and `WM_SETFOCUS`. `WM_ACTIVATEAPP` follows only when the
/// activation comes from another thread's window or from none, since it
/// marks a change of the active thread. A game that never activates its
/// window itself gets keyboard input from this alone; without it, a window
/// shown by `SWP_SHOWWINDOW | SWP_NOACTIVATE` is activated only if winemac
/// happens to activate the application, and otherwise not until it is
/// clicked.
///
/// The caller runs it before [`enter`] styles and shows the window, and
/// outside any [`DrivingGuard`], so the application's procedure receives the
/// activation messages as it does on native. A hidden window is activated
/// too; winemac gives its Cocoa window the focus once [`enter`] shows it.
///
/// `HWND_TOP` raises the window among the windows that are not topmost, the
/// same raise winemac makes whenever it activates a window that is not in
/// front. It never makes the window topmost; the module docs say why.
pub fn activate_focus_window(focus: *mut c_void) {
    if set_window_pos(focus, HWND_TOP, Rect::EMPTY, SWP_NOMOVE | SWP_NOSIZE) {
        debug!(target: LOG_TARGET, "fullscreen: focus window {focus:p} activated");
    } else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "fullscreen: activating the focus window {focus:p} failed; it takes keyboard input \
             only once the user activates it",
        );
    }
}

/// Take `hwnd` fullscreen: no decoration at the mode's size, then set `mode`.
///
/// The window's pre-fullscreen style and rect are captured first so [`leave`]
/// can put it back, in the desktop mode's coordinates since the mode-set
/// comes after. The window is made borderless at the mode's size before the
/// mode-set ([`prepare_fullscreen_window`]) and covers the monitor after it.
/// The z-order is deliberately untouched; see the module docs.
/// With `manage_window` false (`D3DCREATE_NOWINDOWCHANGES`) the window half
/// is skipped: the state is captured, the window is left to the app, and
/// every later window transition is a no-op. The mode is set either way.
/// `held` is the mode of the session this one replaces, when a `Reset`
/// moves a fullscreen device to another window, so a rate it set is undone
/// as [`update`] would undo it; a new device holds none.
pub fn enter(
    hwnd: *mut c_void,
    manage_window: bool,
    mode: Option<ModeRequest>,
    held: Option<ModeRequest>,
) -> SavedWindow {
    // Held across the mode-set too: win32u broadcasts `WM_DISPLAYCHANGE`
    // synchronously from inside it, and a game handler that answers by
    // resizing its window bounces a `WM_SIZE` the subclass would otherwise
    // auto-resize on; the window is placed right after anyway.
    let _driving = DrivingGuard::new(hwnd);
    let mut saved = SavedWindow {
        hwnd,
        style: window_long(hwnd, GWL_STYLE),
        exstyle: window_long(hwnd, GWL_EXSTYLE),
        rect: window_rect(hwnd).unwrap_or(Rect::EMPTY),
        guard: mtld3d_core::fullscreen_resize::ExternalResizeGuard::new(),
        mode: None,
        manage_window,
    };
    let manage = !window_changes_suppressed(&saved);
    if manage {
        log_window_write(hwnd, "entering fullscreen");
        prepare_fullscreen_window(hwnd, &saved, mode);
    }
    let outcome = set_requested_mode(mode, held);
    saved.mode = outcome.held_after(held);
    let placement = if manage {
        apply_fullscreen_window(hwnd, &saved)
    } else {
        WindowPlacement::AppOwned
    };
    info!(
        target: LOG_TARGET,
        "fullscreen entered on window {hwnd:p}: {outcome}; {placement}",
    );
    saved
}

/// End the present rect of the window a `Reset` moves the session away from.
///
/// The window keeps its style and rect, but the device no longer presents
/// into it. With the present rect left on it, win32u would keep it over the
/// whole monitor whatever rect the game gives it next.
pub fn leave_behind(saved: &SavedWindow) {
    if saved.manage_window && is_window(saved.hwnd) {
        set_present_rect(saved.hwnd, Rect::EMPTY);
    }
}

/// Re-apply mode and window rect for a device that stayed fullscreen across a `Reset`.
///
/// The saved window state is the one captured on the way in and is left
/// alone: a Reset between two fullscreen present params must still restore
/// the *pre-fullscreen* window when the device finally leaves. The mode
/// follows the new request (compare-first, so a same-mode Reset sets
/// nothing). A rate the session set at the registry mode's size that the
/// new request drops, or names one user32 refuses instead of, is undone
/// ([`mode_set_plan`]). The re-assert guard refills: a game-driven Reset is
/// a fresh session.
///
/// A window that is in place already is not written to
/// ([`fullscreen_rect_in_place`]). Each write sends the window messages, for
/// which the caller waits with the device's lock held. When `Reset` runs on
/// another thread than the window's, and the window's thread is waiting for
/// that lock, neither would ever go on. Any change of the mode or the window
/// still has to be written, so such a `Reset` can still end that way; D3D9
/// asks for `Reset` on the thread that handles the window's messages.
pub fn update(saved: &mut SavedWindow, mode: Option<ModeRequest>) {
    let _driving = DrivingGuard::new(saved.hwnd);
    let outcome = set_requested_mode(mode, saved.mode);
    saved.mode = outcome.held_after(saved.mode);
    let placement = if window_changes_suppressed(saved) {
        WindowPlacement::AppOwned
    } else {
        saved.guard.reset();
        if outcome.left_display_alone()
            && let Some(rect) = fullscreen_rect_in_place(saved)
        {
            WindowPlacement::AlreadyPlaced(rect.label())
        } else {
            log_window_write(saved.hwnd, "staying fullscreen across a Reset");
            apply_fullscreen_window(saved.hwnd, saved)
        }
    };
    info!(
        target: LOG_TARGET,
        "fullscreen kept across Reset on window {:p}: {outcome}; {placement}",
        saved.hwnd,
    );
}

/// Re-assert the mode and the monitor rect after the app is activated again.
///
/// The focus-regain half of the mode contract: deactivation put the registry
/// mode back (see the cursor subclass's `WM_ACTIVATEAPP` handling), so the
/// device's mode is set again and the window re-covers the monitor, whose
/// rect is the mode's once more. Nothing to do for a device that set no
/// mode, except re-covering a managed window. A rate user32 refuses this
/// time leaves the session holding the size alone, as [`update`] does; a
/// refused size keeps the mode held, to be asked for at the next activation.
pub fn reactivate(saved: &mut SavedWindow) {
    let _driving = DrivingGuard::new(saved.hwnd);
    let outcome = set_requested_mode(saved.mode, saved.mode);
    if let Some(mode) = outcome.held_after(saved.mode) {
        saved.mode = Some(mode);
    }
    let placement = if window_changes_suppressed(saved) {
        WindowPlacement::AppOwned
    } else {
        saved.guard.reset();
        log_window_write(saved.hwnd, "app activated");
        apply_fullscreen_window(saved.hwnd, saved)
    };
    info!(
        target: LOG_TARGET,
        "app activated, fullscreen re-asserted on window {:p}: {outcome}; {placement}",
        saved.hwnd,
    );
}

/// Put the registry display mode back after the app lost focus.
///
/// The focus-loss half of the mode contract, run from the cursor subclass's
/// `WM_ACTIVATEAPP FALSE`. The window stays where it is, and [`reactivate`]
/// re-covers the monitor when the app comes back. Native D3D9 minimises the
/// window here and loses a plain device until the game resets it; mtld3d does
/// neither, since it takes no exclusive mode that could be lost
/// (`docs/STATUS.md`).
///
/// It takes the window and the session's mode rather than the session: the
/// restore broadcasts `WM_DISPLAYCHANGE` synchronously, which can re-enter
/// the subclass and borrow the device mutably, so no borrow of the device
/// may span it. `held` decides whether the restore compares the rate
/// ([`held_rate`]).
///
/// A present rect of a mode smaller than the desktop ends with the mode:
/// win32u would keep the window over the whole desktop, where the mode's
/// window covers a part of it. The desktop's own size keeps it, so the window
/// stays on the screen when the game moves it before [`reactivate`] runs.
pub(super) fn deactivate(hwnd: *mut c_void, held: Option<ModeRequest>) {
    if let (Some(mode), Some(desktop)) = (held, query_display_mode(ENUM_REGISTRY_SETTINGS))
        && (mode.width, mode.height) != (desktop.width, desktop.height)
    {
        set_present_rect(hwnd, Rect::EMPTY);
    }
    let restore = restore_registry_mode(held_rate(held) != 0);
    log!(
        target: LOG_TARGET,
        if restore.failed() { Level::Warn } else { Level::Info },
        "app deactivated, fullscreen window {hwnd:p} left in place: {restore}",
    );
}

/// Answer an external resize of a fullscreen device's window.
///
/// The window is supposed to cover the monitor, whose rect is the mode's
/// while one is set; games that manage their own window resize it to their
/// mode's outer rect after a Reset, a few pixels off. Re-apply the monitor
/// rect, bounded by the [`ExternalResizeGuard`] so a window manager that
/// keeps clamping the window back gets a one-shot warning instead of a fight.
/// This runs from a posted message, and a window minimised since the resize
/// is left alone: its restore sends a `WM_SIZE` of its own.
///
/// [`ExternalResizeGuard`]: mtld3d_core::fullscreen_resize::ExternalResizeGuard
pub fn reassert_cover(saved: &mut SavedWindow, incoming: (u32, u32)) {
    use mtld3d_core::fullscreen_resize::ExternalResizeAction;

    if window_changes_suppressed(saved) || is_minimised(saved.hwnd) {
        return;
    }
    let Some(rect) = primary_monitor_rect() else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "GetMonitorInfo failed; fullscreen window not re-asserted after an external resize",
        );
        return;
    };
    let monitor = (rect.width().cast_unsigned(), rect.height().cast_unsigned());
    let action = saved.guard.decide(incoming, monitor);
    let reasserts = saved.guard.reasserts();
    let (hwnd, mode) = (saved.hwnd, SessionMode::new(saved.mode));
    match action {
        ExternalResizeAction::Covered => {
            debug!(
                target: LOG_TARGET,
                "external resize of fullscreen window {hwnd:p} to {}x{} covers the monitor rect \
                 {}; left as it is",
                incoming.0, incoming.1, rect.label(),
            );
        }
        ExternalResizeAction::Reassert => {
            let placement = apply_fullscreen_window(hwnd, saved);
            // Bounded by the guard's budget between refills, and by the info
            // cap across them (see `REASSERTS_LOGGED_AT_INFO`).
            let level = if reasserts <= REASSERTS_LOGGED_AT_INFO {
                Level::Info
            } else {
                Level::Debug
            };
            log!(
                target: LOG_TARGET,
                level,
                "external resize of fullscreen window {hwnd:p} to {}x{} against the monitor rect \
                 {} ({mode}); re-assert {reasserts} of this session: {placement}{}",
                incoming.0, incoming.1, rect.label(),
                if reasserts == REASSERTS_LOGGED_AT_INFO {
                    "; later re-asserts of this session log at debug"
                } else {
                    ""
                },
            );
        }
        ExternalResizeAction::Suppressed => {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "the window manager keeps re-sizing the fullscreen window {hwnd:p} to {}x{} \
                 against the monitor rect {} ({mode}) after {reasserts} re-assert(s) this \
                 session; leaving it, the back buffer keeps its size and present scales the \
                 frame",
                incoming.0, incoming.1, rect.label(),
            );
        }
    }
}

/// A windowed style made fullscreen: no decoration, but still managed.
///
/// `WS_POPUP | WS_SYSMENU` is what keeps the window in the window manager's
/// hands (and therefore able to take keyboard focus) while the caption and
/// the resize frame go away.
const fn fullscreen_style(style: u32) -> u32 {
    (style | WS_POPUP | WS_SYSMENU) & !(WS_CAPTION | WS_THICKFRAME)
}

/// A windowed extended style made fullscreen: the decoration edges go away.
const fn fullscreen_exstyle(exstyle: u32) -> u32 {
    exstyle & !(WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE)
}

/// Strip the decoration and size `hwnd` to `mode` at the primary monitor's origin.
///
/// [`enter`] runs this before its mode-set, so the mode change finds a
/// borderless window (the module docs say why), and the window's `WM_SIZE`
/// names the back-buffer size the game asked for rather than the desktop's.
/// A request that names no settable mode follows the window, so there the
/// window covers the monitor. [`apply_fullscreen_window`] places the window
/// again after the mode-set, onto the rect the mode-set left, whether it
/// changed the mode, failed, or was emulated.
fn prepare_fullscreen_window(hwnd: *mut c_void, saved: &SavedWindow, mode: Option<ModeRequest>) {
    let _driving = DrivingGuard::new(hwnd);
    strip_decoration(hwnd, saved);
    let Some(monitor) = primary_monitor_rect() else {
        return;
    };
    let rect = mode.map_or(monitor, |mode| Rect {
        right: monitor.left.saturating_add_unsigned(mode.width),
        bottom: monitor.top.saturating_add_unsigned(mode.height),
        ..monitor
    });
    set_window_pos(
        hwnd,
        core::ptr::null_mut(),
        rect,
        SWP_FRAMECHANGED | SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_NOZORDER,
    );
}

/// Give `hwnd` the fullscreen style and extended style of its saved windowed ones.
fn strip_decoration(hwnd: *mut c_void, saved: &SavedWindow) -> (u32, u32) {
    let style = fullscreen_style(saved.style);
    let exstyle = fullscreen_exstyle(saved.exstyle);
    set_window_long(hwnd, GWL_STYLE, style);
    set_window_long(hwnd, GWL_EXSTYLE, exstyle);
    (style, exstyle)
}

/// Log that `hwnd` is about to be written to, and which threads that involves.
///
/// The writes return once the window's thread has answered their messages,
/// and the line of the whole transition comes after them. This one is what a
/// log ends with when they never return.
fn log_window_write(hwnd: *mut c_void, transition: &str) {
    info!(
        target: LOG_TARGET,
        "{transition}: writing the styles and rect of window {hwnd:p} of thread {} from thread {}",
        window_thread_id(hwnd), current_thread_id(),
    );
}

/// The monitor rect, when the window is already as [`apply_fullscreen_window`] would leave it.
///
/// It compares everything that call sets: both styles, the visibility, which
/// is a style bit, the rect, and the client size, since `SWP_FRAMECHANGED`
/// recomputes the client area at an equal rect too. `WS_EX_TOPMOST` is left
/// out, because no style write changes it: a game that made its window
/// topmost keeps it. A window with a menu or a dialog frame is never in
/// place, since its client area does not cover the monitor. The z-order and
/// the activation are not compared, because the call leaves both alone. The
/// reads send no message. Only good for a display mode that was not touched:
/// the window's physical rect follows a mode change on its next move alone.
fn fullscreen_rect_in_place(saved: &SavedWindow) -> Option<Rect> {
    let monitor = primary_monitor_rect()?;
    let size = (
        monitor.width().cast_unsigned(),
        monitor.height().cast_unsigned(),
    );
    let exstyle = window_long(saved.hwnd, GWL_EXSTYLE) ^ fullscreen_exstyle(saved.exstyle);
    let in_place = window_long(saved.hwnd, GWL_STYLE) == fullscreen_style(saved.style) | WS_VISIBLE
        && exstyle & !WS_EX_TOPMOST == 0
        && window_rect(saved.hwnd).is_some_and(|rect| rect.same_as(&monitor))
        && client_size(saved.hwnd, None) == Some(size);
    in_place.then_some(monitor)
}

/// Strip the decoration and stretch `hwnd` over the primary monitor.
///
/// Runs after the mode-set of [`enter`], [`update`] and [`reactivate`], and
/// on an external resize ([`reassert_cover`]). win32u recomputes a window's
/// physical rect only on its next `SetWindowPos`, so this is also what puts
/// the `NSWindow` onto the physical monitor once the mode is in place.
/// Returns where the window went, for the caller's transition line.
fn apply_fullscreen_window(hwnd: *mut c_void, saved: &SavedWindow) -> WindowPlacement {
    let _driving = DrivingGuard::new(hwnd);
    let (style, exstyle) = strip_decoration(hwnd, saved);

    let Some(rect) = primary_monitor_rect() else {
        warn!(target: LOG_TARGET, "GetMonitorInfo failed — device window not resized to the monitor");
        return WindowPlacement::NoMonitor;
    };
    set_present_rect(hwnd, rect);
    // Deliberately `SWP_NOZORDER` rather than `HWND_TOPMOST`. Raising a
    // window to the topmost level makes Wine's mac driver re-derive the Cocoa
    // window's level and parent (`set_cocoa_window_properties` →
    // `macdrv_set_cocoa_parent_window`), which hops to the main thread via
    // `OnMainThread` while still holding winemac's per-window lock. A focus
    // event arriving in that window re-enters `NtUserSetWindowPos` on another
    // thread, blocks on the same lock, and the process deadlocks; observed
    // reproducibly in the d3d9 `visual` conformance subtest.
    //
    // Nothing is lost: a borderless window covering the monitor already looks
    // fullscreen, and leaving the z-order alone keeps the window manager in
    // charge of stacking, which is the better macOS citizen anyway.
    set_window_pos(
        hwnd,
        core::ptr::null_mut(),
        rect,
        SWP_FRAMECHANGED | SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_NOZORDER,
    );
    debug!(
        target: LOG_TARGET,
        "fullscreen window {}x{} at ({}, {}), style {style:#010x}/{exstyle:#010x}",
        rect.width(), rect.height(), rect.left, rect.top,
    );
    WindowPlacement::Placed(rect.label())
}

/// Leave fullscreen provisionally, restoring its current state if `accept` rejects it.
///
/// Client-area validation must see the restored window. Keep the original
/// session intact for a retry, and roll back to the actual display mode and
/// window state, which the application may have changed while fullscreen.
/// A failed snapshot rejects the transition before anything moves. The
/// rollback's mode-set is logged at info before it is made
/// ([`ModeSetAttempt`]).
pub fn try_leave(saved: &SavedWindow, kind: LeaveKind, accept: impl FnOnce() -> bool) -> bool {
    let mut mode = empty_devmode();
    if !enum_display_settings(ENUM_CURRENT_SETTINGS, &mut mode) {
        warn!(target: LOG_TARGET, "cannot snapshot the display mode for a windowed Reset");
        return false;
    }
    let rect = if saved.manage_window && is_window(saved.hwnd) {
        let Some(rect) = window_rect(saved.hwnd) else {
            warn!(target: LOG_TARGET, "cannot snapshot the fullscreen window for a windowed Reset");
            return false;
        };
        Some(rect)
    } else {
        None
    };
    let style = window_long(saved.hwnd, GWL_STYLE);
    let exstyle = window_long(saved.hwnd, GWL_EXSTYLE);
    // Covers the display-change broadcasts as well as both window moves:
    // the provisional geometry must never trigger a device auto-resize.
    let _driving = DrivingGuard::new(saved.hwnd);
    leave(saved, kind, &LeaveReason::ProvisionalWindowedReset);
    if accept() {
        return true;
    }
    let snapshot = reported_mode(display_mode_from_devmode(&mode));
    let was = query_display_mode(ENUM_CURRENT_SETTINGS).map_or(UNREAD_MODE, reported_mode);
    info!(target: LOG_TARGET, "{}", ModeSetAttempt::rollback(snapshot, was));
    let result = change_display_settings(Some(&mut mode), CDS_FULLSCREEN);
    // A window with no snapshot was the app's or was already destroyed, and
    // is left as it is.
    let untouched = if saved.manage_window {
        WindowPlacement::Gone
    } else {
        WindowPlacement::AppOwned
    };
    let placement = rect.map_or(untouched, |rect| {
        set_window_long(saved.hwnd, GWL_STYLE, style);
        set_window_long(saved.hwnd, GWL_EXSTYLE, exstyle);
        set_present_rect(saved.hwnd, primary_monitor_rect().unwrap_or(rect));
        set_window_pos(
            saved.hwnd,
            core::ptr::null_mut(),
            rect,
            SWP_FRAMECHANGED | SWP_NOACTIVATE | SWP_NOZORDER,
        );
        WindowPlacement::Placed(rect.label())
    });
    if result == DISP_CHANGE_SUCCESSFUL {
        info!(
            target: LOG_TARGET,
            "windowed Reset rejected, fullscreen kept on window {:p}: display mode {snapshot} \
             put back; {placement}",
            saved.hwnd,
        );
    } else {
        warn!(
            target: LOG_TARGET,
            "windowed Reset rejected, fullscreen kept on window {:p}: putting display mode \
             {snapshot} back failed (ret={result}); {placement}",
            saved.hwnd,
        );
    }
    false
}

/// Restore the display mode and the window state captured by [`enter`], as `kind` says.
///
/// One line names `reason`, the registry restore and where the window went.
pub fn leave(saved: &SavedWindow, kind: LeaveKind, reason: &LeaveReason) {
    // Leaving fullscreen (windowed `Reset` or device destruction) puts the
    // registry display mode back first, matching native D3D9's order (mode
    // restore, then window restore), so the saved rect lands in the space it
    // was captured in. No-op when the mode is already the desktop's.
    //
    // An extended device keeps the window where it is, which is where it
    // stands before the mode restore. D3D9Ex leaves its position and size
    // alone; this passes the rect read here to the final `SetWindowPos`
    // instead, which on Windows is the same rect. Under Wine on macOS the
    // restore can move the window: AppKit keeps a window it still shows
    // below the menu bar when the screen changes, and Wine applies that move
    // to the Win32 rect whenever the thread processes driver events, as it
    // does while the mode change's `WM_DISPLAYCHANGE` broadcast waits for
    // other threads' windows. The explicit rect undoes that move. A move the
    // application's own procedure makes during the restore, answering the
    // broadcast or the driver's move, is the application's, and the window
    // stays where it put it. A move another thread makes in that span is
    // undone with the driver's, which on Windows would stay;
    // `CONFORMANCE.md` keeps that as a divergence. A child window's rect is
    // in its parent's space, not the screen's, so it is left alone.
    let kept = match kind {
        LeaveKind::Extended if window_long(saved.hwnd, GWL_STYLE) & WS_CHILD == 0 => {
            window_rect(saved.hwnd)
        }
        LeaveKind::Extended | LeaveKind::Plain => None,
    };
    let watch = kept.map(|_| LeaveWatchGuard::new(saved.hwnd));
    let restore = restore_registry_mode(held_rate(saved.mode) != 0);
    let kept = match (kept, watch.as_ref().is_some_and(LeaveWatchGuard::app_moved)) {
        (Some(_), true) => KeptRect::AppMoved,
        (Some(rect), false) => KeptRect::Read(rect),
        (None, _) => KeptRect::Unread,
    };
    drop(watch);
    let placement = restore_window(saved, kind, &kept);
    log!(
        target: LOG_TARGET,
        if restore.failed() { Level::Warn } else { Level::Info },
        "fullscreen left ({reason}) on window {:p}: {restore}; {placement}",
        saved.hwnd,
    );
}

/// Where an extended device's leave puts the window, as [`leave`] decided it.
enum KeptRect {
    /// The rect read before the mode restore, put back explicitly.
    Read(Rect),
    /// The application moved the window during the restore; it stays there.
    AppMoved,
    /// No rect was read (a plain device, a child window, or an unreadable rect).
    Unread,
}

/// Put the window back as [`enter`] found it and `kind` says, saying where it went.
///
/// `kept` is used by an extended device alone: the rect it leaves the window
/// at, or the position and size it leaves alone when the application moved
/// the window during the restore or the rect could not be read.
fn restore_window(saved: &SavedWindow, kind: LeaveKind, kept: &KeptRect) -> WindowPlacement {
    if window_changes_suppressed(saved) {
        return WindowPlacement::AppOwned;
    }
    let _driving = DrivingGuard::new(saved.hwnd);
    let hwnd = saved.hwnd;
    if !is_window(hwnd) {
        return WindowPlacement::Gone;
    }
    set_present_rect(hwnd, Rect::EMPTY);

    // WS_VISIBLE changed because *we* changed it, so it is excluded from both
    // the comparison and the restored value: the window keeps whatever
    // visibility it has now. The z-order is never touched on the way in, so
    // there is nothing to put back. A window the game made topmost since
    // stays topmost, which no style write changes, and that is no change of
    // the style by the game.
    let style = window_long(hwnd, GWL_STYLE);
    let exstyle = window_long(hwnd, GWL_EXSTYLE);
    let ours = style & !WS_VISIBLE == fullscreen_style(saved.style) & !WS_VISIBLE
        && (exstyle ^ fullscreen_exstyle(saved.exstyle)) & !WS_EX_TOPMOST == 0;
    // Only put the style back if the game did not touch it while fullscreen.
    // Titles that swap styles themselves before Reset-ing to windowed expect
    // their own value to survive, so an app-modified style stays.
    if ours {
        set_window_long(
            hwnd,
            GWL_STYLE,
            saved.style & !WS_VISIBLE | style & WS_VISIBLE,
        );
        set_window_long(hwnd, GWL_EXSTYLE, saved.exstyle);
    }

    // An extended device gives the window back the visibility it had before
    // fullscreen showed it; a plain device keeps the visibility the window
    // has now.
    let visible = match kind {
        LeaveKind::Extended => saved.style,
        LeaveKind::Plain => style,
    } & WS_VISIBLE
        != 0;
    let show = match (kind, visible) {
        (_, true) => SWP_SHOWWINDOW,
        (LeaveKind::Extended, false) => SWP_HIDEWINDOW,
        (LeaveKind::Plain, false) => 0,
    };
    // An extended device leaves the window where fullscreen put it, at the
    // rect read before the mode restore. A window whose rect we never managed
    // to read stays where it is too, rather than being teleported to a zero
    // rect at the desktop origin.
    let unknown_rect = saved.rect.width() == 0 || saved.rect.height() == 0;
    let (rect, geometry) = match (kind, kept) {
        (LeaveKind::Extended, KeptRect::Read(kept)) => (*kept, 0),
        (LeaveKind::Extended, KeptRect::AppMoved | KeptRect::Unread) => {
            (saved.rect, SWP_NOMOVE | SWP_NOSIZE)
        }
        (LeaveKind::Plain, _) if unknown_rect => (saved.rect, SWP_NOMOVE | SWP_NOSIZE),
        (LeaveKind::Plain, _) => (saved.rect, 0),
    };
    // Where the restore left the window, named when the leave puts it back.
    let put_back = match (kind, kept) {
        (LeaveKind::Extended, KeptRect::Read(kept)) => window_rect(hwnd)
            .filter(|now| !now.same_as(kept))
            .map(|now| now.label()),
        _ => None,
    };
    set_window_pos(
        hwnd,
        core::ptr::null_mut(),
        rect,
        SWP_FRAMECHANGED | SWP_NOACTIVATE | SWP_NOZORDER | show | geometry,
    );
    match (kind, kept) {
        (LeaveKind::Extended, KeptRect::AppMoved) => {
            WindowPlacement::KeptAppMove { shown: visible }
        }
        (LeaveKind::Extended, _) => WindowPlacement::KeptFullscreen {
            shown: visible,
            put_back,
        },
        (LeaveKind::Plain, _) if unknown_rect => WindowPlacement::Unmoved,
        (LeaveKind::Plain, _) => WindowPlacement::Placed(saved.rect.label()),
    }
}
