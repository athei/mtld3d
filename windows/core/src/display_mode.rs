//! Display-mode policy for a fullscreen device.
//!
//! The pure rules behind `IDirect3D9::EnumAdapterModes` and the mode-set a
//! fullscreen device performs: which of the modes Win32 enumerates a
//! fullscreen device may set, which of those are served to the game, how
//! a mode request is retried, and which mode a fullscreen device reports.
//! The Win32 calls live in the d3d9 crate; this module only decides.

use core::{cmp::Reverse, fmt};

use mtld3d_types::{D3DDISPLAYMODE, D3DFMT_X8R8G8B8, D3DPRESENT_PARAMETERS};

#[cfg(test)]
mod tests;

/// A display mode a fullscreen device asks user32 for, or one user32 reports.
///
/// In a request `refresh_hz` is the game's `FullScreen_RefreshRateInHz`, 0
/// for "any"; in a reported mode it is the rate user32 answers, 0 when it
/// does not know it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModeRequest {
    pub width: u32,
    pub height: u32,
    pub refresh_hz: u32,
}

impl fmt::Display for ModeRequest {
    /// `1280x720@60Hz`, or `1280x720` for a request that takes any refresh rate.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.width, self.height)?;
        if self.refresh_hz != 0 {
            write!(f, "@{}Hz", self.refresh_hz)?;
        }
        Ok(())
    }
}

/// What one mode-set did, as a fullscreen transition's log line names it.
pub enum ModeSetOutcome {
    /// No settable mode was asked for, so none was set.
    ///
    /// A fullscreen request whose size is no display mode follows the window
    /// instead, and a session that set no mode has none to re-assert.
    NoMode,
    /// The requested size, at the requested rate or any, was the current mode already.
    AlreadyCurrent(ModeRequest),
    /// User32 set `set` for `requested`, replacing the mode `was`.
    ///
    /// `set` is `requested` without its refresh rate when user32 refused the
    /// rate and took the retry without it ([`ModeSetPlan::Resize`]). `was`
    /// carries its rate, 0 when user32 did not report one, so a change of
    /// rate alone names both rates.
    Changed {
        requested: ModeRequest,
        set: ModeRequest,
        was: ModeRequest,
    },
    /// The size was current and user32 refused the rate `requested` names.
    ///
    /// The display ends at `ended`, a mode of the right size, so the window,
    /// the back buffer and the mouse space need nothing else. `ended` is the
    /// mode before the request, or the registry mode when the refusal undid a
    /// rate the session had set ([`ModeSetPlan::RateOnly`]). `restore_failed`
    /// is set when that undo was tried and user32 refused it.
    RateRefused {
        requested: ModeRequest,
        ended: ModeRequest,
        restore_failed: bool,
    },
    /// The request names no rate, so the rate the session had set was undone.
    ///
    /// [`ModeSetPlan::UndoRate`]: the registry mode was put back and the
    /// display ends at `ended`, unless user32 refused the restore
    /// (`restore_failed`).
    RateUndone {
        requested: ModeRequest,
        ended: ModeRequest,
        restore_failed: bool,
    },
    /// User32 refused every attempt at `requested`.
    Refused(ModeRequest),
}

impl ModeSetOutcome {
    /// The mode the session holds after this outcome, `None` when it set none.
    ///
    /// It is the request at the rate that took, so a re-assert asks for what
    /// the game asked for and user32 granted. A refused rate is held without
    /// it, whether refused alone or on a resize whose retry without it took:
    /// the same rate would be refused again, the size alone is what the
    /// session needs back after a deactivation, and a held rate is one this
    /// device set ([`held_rate`]). An undone rate is held without one too, so
    /// the registry restore compares the size alone ([`registry_mode_current`]).
    #[must_use]
    pub const fn mode_in_place(&self) -> Option<ModeRequest> {
        match *self {
            Self::Changed { requested, set, .. } => Some(ModeRequest {
                refresh_hz: set.refresh_hz,
                ..requested
            }),
            Self::AlreadyCurrent(requested) | Self::RateUndone { requested, .. } => Some(requested),
            Self::RateRefused { requested, .. } => Some(ModeRequest {
                refresh_hz: 0,
                ..requested
            }),
            Self::NoMode | Self::Refused(_) => None,
        }
    }

    /// Whether the request reached no display mode call, so the display is as it was before.
    ///
    /// Every other outcome made a call, a refused one included, and a window
    /// placed before it has to be placed again: win32u recomputes a window's
    /// physical rect only when the window is next moved.
    #[must_use]
    pub const fn left_display_alone(&self) -> bool {
        matches!(self, Self::NoMode | Self::AlreadyCurrent(_))
    }

    /// The mode a session that held `held` holds after this outcome.
    ///
    /// [`Self::mode_in_place`], except that an undo user32 refused keeps
    /// `held`: the display is still at the rate the session set, and holding
    /// that rate has the next focus loss or leave try the registry restore
    /// again with the rate compared ([`registry_mode_current`]).
    #[must_use]
    pub const fn held_after(&self, held: Option<ModeRequest>) -> Option<ModeRequest> {
        match *self {
            Self::RateRefused {
                restore_failed: true,
                ..
            }
            | Self::RateUndone {
                restore_failed: true,
                ..
            } => held,
            _ => self.mode_in_place(),
        }
    }
}

impl fmt::Display for ModeSetOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoMode => f.write_str("no display mode set"),
            Self::AlreadyCurrent(mode) => write!(f, "display mode {mode} already current"),
            Self::Changed {
                requested,
                set,
                was,
            } => {
                write!(f, "display mode {set} set")?;
                if set != requested {
                    write!(f, " for a {requested} request")?;
                }
                write!(f, " (was {was})")
            }
            Self::RateRefused {
                requested,
                ended,
                restore_failed,
            } => {
                write!(
                    f,
                    "display mode {ended} in place, {}Hz refused",
                    requested.refresh_hz
                )?;
                if *restore_failed {
                    f.write_str(", undoing the rate this device set failed")?;
                }
                Ok(())
            }
            Self::RateUndone {
                requested,
                ended,
                restore_failed,
            } => {
                write!(
                    f,
                    "display mode {ended} in place for a {requested} request, "
                )?;
                f.write_str(if *restore_failed {
                    "undoing the rate this device set failed"
                } else {
                    "the rate this device set undone"
                })
            }
            Self::Refused(mode) => write!(f, "display mode {mode} refused"),
        }
    }
}

/// One `ChangeDisplaySettingsW` call of a mode-set, as the line logged before the call names it.
///
/// The line is written before the call, so a mode-set that never returns
/// still names the mode it asked for, the call's flags, and the mode it was
/// leaving. Every line starts with `display: setting`.
pub struct ModeSetAttempt {
    kind: AttemptKind,
    mode: ModeRequest,
    was: ModeRequest,
}

impl ModeSetAttempt {
    /// A fullscreen device's attempt at `attempt` over the current mode `was`.
    #[must_use]
    pub const fn fullscreen(attempt: ModeRequest, was: ModeRequest) -> Self {
        Self {
            kind: AttemptKind::Fullscreen,
            mode: attempt,
            was,
        }
    }

    /// Putting the registry mode `registry` back over the current mode `was`.
    #[must_use]
    pub const fn registry(registry: ModeRequest, was: ModeRequest) -> Self {
        Self {
            kind: AttemptKind::Registry,
            mode: registry,
            was,
        }
    }

    /// Putting the fullscreen mode `snapshot` back over `was` after a rejected leave.
    #[must_use]
    pub const fn rollback(snapshot: ModeRequest, was: ModeRequest) -> Self {
        Self {
            kind: AttemptKind::Rollback,
            mode: snapshot,
            was,
        }
    }
}

impl fmt::Display for ModeSetAttempt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (mode, was) = (self.mode, self.was);
        match self.kind {
            AttemptKind::Fullscreen => write!(
                f,
                "display: setting {mode} with ChangeDisplaySettingsW(CDS_FULLSCREEN) (was {was})"
            ),
            AttemptKind::Registry => write!(
                f,
                "display: setting the registry mode {mode} with ChangeDisplaySettingsW(NULL, 0) \
                 (was {was})"
            ),
            AttemptKind::Rollback => write!(
                f,
                "display: setting {mode} back with ChangeDisplaySettingsW(CDS_FULLSCREEN) (was \
                 {was})"
            ),
        }
    }
}

/// What putting the registry display mode back did, as a log line names it.
///
/// Each mode carries its rate, 0 when user32 did not report one.
pub enum RegistryRestore {
    /// The current or the registry mode could not be read, so nothing changed.
    Unreadable,
    /// The registry mode was the current mode already ([`registry_mode_current`]).
    AlreadyCurrent(ModeRequest),
    /// The registry mode `registry` replaced the mode `was`.
    Restored {
        registry: ModeRequest,
        was: ModeRequest,
    },
    /// `ChangeDisplaySettingsW` answered `ret` putting `registry` back over `was`.
    Failed {
        registry: ModeRequest,
        was: ModeRequest,
        ret: i32,
    },
}

impl RegistryRestore {
    /// `true` when the restore was attempted and user32 refused it.
    #[must_use]
    pub const fn failed(&self) -> bool {
        matches!(self, Self::Failed { .. })
    }
}

impl fmt::Display for RegistryRestore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable => f.write_str("display mode unreadable, left as it is"),
            Self::AlreadyCurrent(registry) => {
                write!(f, "registry display mode {registry} already current")
            }
            Self::Restored { registry, was } => {
                write!(f, "registry display mode {registry} restored (was {was})")
            }
            Self::Failed { registry, was, ret } => write!(
                f,
                "restoring the registry display mode {registry} over {was} failed (ret={ret})"
            ),
        }
    }
}

/// What a mode-set has to do for one request, against the mode that is current.
///
/// Each arm carries the request with a rate of 1 read as "any" (0), as Win32
/// reads it ([`effective_refresh`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModeSetPlan {
    /// The size is current and the rate is current or "any": nothing to set.
    ///
    /// The request keeps its rate only when the session had set that rate;
    /// a rate the display ran at already was not set by this device, and a
    /// session holding it would have the registry restore compare a rate it
    /// never touched ([`registry_mode_current`]). A request for any rate is
    /// also current when the session had set a rate at a size other than the
    /// registry mode's: there is no defined rate to go back to there, and the
    /// mode in place satisfies "any".
    Current(ModeRequest),
    /// The size is current and the request names a rate the display does not run at.
    ///
    /// One attempt, at that rate. A retry without the rate would set the mode
    /// that is already there and broadcast `WM_DISPLAYCHANGE` for nothing.
    /// With `undo_if_refused`, the session had set a rate at the registry
    /// mode's size; a refusal leaves it holding none, so the registry mode is
    /// put back rather than leaving the display at a rate nothing asks for.
    RateOnly {
        request: ModeRequest,
        undo_if_refused: bool,
    },
    /// The request names no rate and the session had set one at the registry mode's size.
    ///
    /// No attempt: the registry mode is put back, so the display leaves the
    /// rate nothing asks for any more, as it would after one focus change.
    /// It goes to the registry mode as the size restore does, not to the mode
    /// current before the device's first rate change: the D3D9 contract
    /// restores the registry mode, and Wine owns what that mode is.
    UndoRate(ModeRequest),
    /// Another size: the request as asked, then, when it names a rate, without it.
    ///
    /// The game picked the rate from a list that need not name the rate the
    /// display runs at, and where a native driver rounds, win32u rejects a
    /// rate its mode list does not carry.
    Resize(ModeRequest),
}

impl ModeSetPlan {
    /// The request this plan is for, its rate of 1 read as "any".
    #[must_use]
    pub const fn request(self) -> ModeRequest {
        match self {
            Self::Current(request)
            | Self::RateOnly { request, .. }
            | Self::UndoRate(request)
            | Self::Resize(request) => request,
        }
    }

    /// The `ChangeDisplaySettingsW` attempts, in order, until one succeeds.
    pub fn attempts(self) -> impl Iterator<Item = ModeRequest> {
        let (first, retry) = match self {
            Self::Current(_) | Self::UndoRate(_) => (None, None),
            Self::RateOnly { request, .. } => (Some(request), None),
            Self::Resize(request) => (
                Some(request),
                (request.refresh_hz != 0).then_some(ModeRequest {
                    refresh_hz: 0,
                    ..request
                }),
            ),
        };
        first.into_iter().chain(retry)
    }

    /// Whether the registry mode is put back when no attempt succeeds.
    ///
    /// [`ModeSetPlan::UndoRate`] makes no attempt and always does;
    /// [`ModeSetPlan::RateOnly`] does when its refusal leaves a rate the
    /// session set and no longer holds.
    #[must_use]
    pub const fn restores_registry(self) -> bool {
        match self {
            Self::UndoRate(_) => true,
            Self::RateOnly {
                undo_if_refused, ..
            } => undo_if_refused,
            Self::Current(_) | Self::Resize(_) => false,
        }
    }

    /// The outcome when no attempt succeeded, or there was none to make.
    ///
    /// `ended` is the mode the display is at afterwards, read once any
    /// registry restore ([`Self::restores_registry`]) is done, and
    /// `restore_failed` says user32 refused that restore. A refused
    /// rate leaves a mode of the right size in place, so the window, the back
    /// buffer and the mouse space are right as they are: that is
    /// [`ModeSetOutcome::RateRefused`], not the monitor-covering fallback of
    /// [`ModeSetOutcome::Refused`].
    #[must_use]
    pub const fn fallback(self, ended: ModeRequest, restore_failed: bool) -> ModeSetOutcome {
        match self {
            Self::Current(request) => ModeSetOutcome::AlreadyCurrent(request),
            Self::UndoRate(requested) => ModeSetOutcome::RateUndone {
                requested,
                ended,
                restore_failed,
            },
            Self::RateOnly { request, .. } => ModeSetOutcome::RateRefused {
                requested: request,
                ended,
                restore_failed,
            },
            Self::Resize(request) => ModeSetOutcome::Refused(request),
        }
    }
}

/// How far user32's read-back of a rate this device set may be from that rate, in Hz.
///
/// [`mode_set_plan`] says why.
pub const HELD_RATE_READ_BACK_HZ: u32 = 1;

/// Decide what setting `request` takes when `current` is the display's mode.
///
/// `current` and `registry` are the size and rate
/// `EnumDisplaySettingsW(ENUM_CURRENT_SETTINGS)` and `(ENUM_REGISTRY_SETTINGS)`
/// report, `None` when unread; an unread current mode counts as another size.
/// `held` is the mode the session holds from its previous mode-set, `None`
/// for a session that is just starting.
///
/// The rate counts as well as the size: a game that asks for 60 Hz at the
/// desktop's own size is owed the rate, and where Wine's mode-set is real
/// the display then runs at it. A current rate of 0 or 1 is unknown and
/// matches no named rate, so a named rate is asked for; this is stricter
/// than [`registry_mode_current`], where an unknown rate matches any, because
/// asking costs one attempt while a wrong restore switches the user's
/// display. winemac reads a CoreGraphics rate of 0 as 60, so under Wine on a
/// Mac user32 reports no unknown rate.
///
/// A session that had set a rate at this size (`held` names one,
/// [`held_rate`]) and is now asked for any rate, or for one user32 refuses,
/// holds no rate after it, so the rate it set is undone where the size is
/// the registry mode's ([`ModeSetPlan::UndoRate`], [`ModeSetPlan::RateOnly`]);
/// at another size there is no defined rate to go back to and the mode stays
/// as it is. The same rate again sets nothing and stays held; another rate is
/// asked for.
///
/// The same rate is in place when the current rate is within
/// [`HELD_RATE_READ_BACK_HZ`] of it: a mode with a fractional rate is listed
/// and read back at different integers (winemac lists 47.95 Hz as 47 and
/// reads the mode back as 48), and an exact compare would set it again on
/// every `Reset` and activation. Only a held rate gets that slack, since the
/// device knows it set that mode; a rate it did not set is compared exactly,
/// so a game asking for 59 Hz on a display at 60 still asks user32 for 59. A
/// held rate within 1 Hz of the registry rate therefore counts as in place
/// after a focus-loss restore too, and activation sets nothing.
#[must_use]
pub const fn mode_set_plan(
    request: ModeRequest,
    current: Option<((u32, u32), u32)>,
    held: Option<ModeRequest>,
    registry: Option<((u32, u32), u32)>,
) -> ModeSetPlan {
    let request = ModeRequest {
        refresh_hz: effective_refresh(request.refresh_hz, 0),
        ..request
    };
    let Some(((width, height), current_hz)) = current else {
        return ModeSetPlan::Resize(request);
    };
    if width != request.width || height != request.height {
        return ModeSetPlan::Resize(request);
    }
    let session_hz = match held {
        Some(mode) if mode.width == width && mode.height == height => held_rate(held),
        _ => 0,
    };
    let at_registry_size = matches!(
        registry,
        Some(((reg_w, reg_h), _)) if reg_w == width && reg_h == height
    );
    let undo = session_hz != 0 && at_registry_size;
    let current_hz = effective_refresh(current_hz, 0);
    let held_in_place = request.refresh_hz == session_hz
        && current_hz != 0
        && current_hz.abs_diff(session_hz) <= HELD_RATE_READ_BACK_HZ;
    if request.refresh_hz == 0 {
        if undo {
            ModeSetPlan::UndoRate(request)
        } else {
            ModeSetPlan::Current(request)
        }
    } else if request.refresh_hz == current_hz || held_in_place {
        let refresh_hz = if request.refresh_hz == session_hz {
            session_hz
        } else {
            0
        };
        ModeSetPlan::Current(ModeRequest {
            refresh_hz,
            ..request
        })
    } else {
        ModeSetPlan::RateOnly {
            request,
            undo_if_refused: undo,
        }
    }
}

/// Whether the registry mode is the current mode already, so restoring it would change nothing.
///
/// Both modes are `((width, height), refresh_hz)`. The sizes must match. The
/// rates are compared only with `compare_rate`, which the caller sets when
/// the session holds a rate this device set: win32u writes the registry mode
/// when the value is absent and explorer rewrites it from the current mode
/// when it starts the desktop, but neither follows a host display change while
/// the wineserver runs, so the two rates can differ without the device having
/// touched them (the user changed the display's rate meanwhile), and
/// restoring then would switch the display against the user's setting.
/// Compared, a rate of 0 or 1
/// on either side is unknown and leaves the size to decide; a wrong restore
/// costs more than a missed one ([`mode_set_plan`] is stricter for that
/// reason).
#[must_use]
pub const fn registry_mode_current(
    current: ((u32, u32), u32),
    registry: ((u32, u32), u32),
    compare_rate: bool,
) -> bool {
    let ((cur_w, cur_h), cur_hz) = current;
    let ((reg_w, reg_h), reg_hz) = registry;
    let (cur_hz, reg_hz) = (effective_refresh(cur_hz, 0), effective_refresh(reg_hz, 0));
    cur_w == reg_w
        && cur_h == reg_h
        && (!compare_rate || cur_hz == 0 || reg_hz == 0 || cur_hz == reg_hz)
}

/// The rate this device set that a session holds, 0 when it holds none.
///
/// `held` is the session's mode in place ([`ModeSetOutcome::mode_in_place`]),
/// which keeps a rate only when the device set it ([`ModeSetPlan::Current`]).
/// A non-zero answer is what makes the registry restore compare rates
/// ([`registry_mode_current`]).
#[must_use]
pub const fn held_rate(held: Option<ModeRequest>) -> u32 {
    match held {
        Some(mode) => effective_refresh(mode.refresh_hz, 0),
        None => 0,
    }
}

/// The sizes a fullscreen device may set, from Win32's mode list.
///
/// `current` (the desktop mode) comes first so it doubles as the adapter
/// display mode. Candidates keep their enumeration order, minus duplicates,
/// anything larger than the desktop on either axis (the display cannot show
/// more pixels than it has, whatever a mode list says) and degenerate sizes.
/// A size of any aspect stays: win32u letterboxes a mode whose aspect is not
/// the display's. The result is never empty: a list that filters down to
/// nothing holds the desktop mode alone. [`served_sizes`] picks what games
/// enumerate from it.
pub fn select_mode_sizes(
    current: (u32, u32),
    candidates: impl IntoIterator<Item = (u32, u32)>,
) -> Vec<(u32, u32)> {
    let (host_w, host_h) = current;
    let mut sizes = vec![current];
    for (w, h) in candidates {
        if w == 0 || h == 0 || !fits_within((w, h), (host_w, host_h)) || sizes.contains(&(w, h)) {
            continue;
        }
        sizes.push((w, h));
    }
    sizes
}

/// Leave out of `settable` every size larger than the display's `panel` on either axis.
///
/// On a scaled desktop Win32 lists sizes up to the backing store, which is
/// larger than the panel, and a mode above the panel renders pixels the
/// display scales away. The desktop, the first entry, always stays: it is the
/// adapter display mode, whatever its size. Every other entry keeps its
/// place. A panel with a zero dimension is unknown and leaves the list as it
/// is. Returns the sizes left out, in list order.
pub fn drop_sizes_above_panel(
    settable: &mut Vec<(u32, u32)>,
    panel: (u32, u32),
) -> Vec<(u32, u32)> {
    let Some(&desktop) = settable.first() else {
        return Vec::new();
    };
    let mut dropped = Vec::new();
    settable.retain(|&size| {
        let keep = size == desktop || fits_panel(size, panel);
        if !keep {
            dropped.push(size);
        }
        keep
    });
    dropped
}

/// Whether `size` fits both `desktop` and, when it is known, `panel` on each axis.
///
/// The same bounds [`select_mode_sizes`] and [`drop_sizes_above_panel`] apply,
/// through the same predicates, so a size Win32 lists that fits is settable,
/// and a request that fits and is still not settable is one Win32 does not
/// list. A panel with a zero dimension is unknown and places no constraint.
#[must_use]
pub const fn fits_display(size: (u32, u32), desktop: (u32, u32), panel: (u32, u32)) -> bool {
    fits_within(size, desktop) && fits_panel(size, panel)
}

/// The sizes `EnumAdapterModes` serves, from the settable ones: smallest first, at most `max`.
///
/// Every settable size is served, ordered by width and then height as a
/// display driver lists its modes, unless `max` is non-zero and smaller than
/// the number of sizes. The bound then keeps the `max` largest sizes by pixel
/// count, ties going to the wider size, and always keeps the desktop (the
/// first entry of `settable`), which is the adapter display mode. The
/// largest sizes stay because they are the display's own and the ones a
/// bounded menu is least able to do without; the smallest go first. The
/// bound is on what a menu shows, not on what a fullscreen request may set,
/// since this never touches [`select_mode_sizes`]' list. `max` comes from
/// `display.maxResolutions`, 0 for no bound.
#[must_use]
pub fn served_sizes(settable: &[(u32, u32)], max: usize) -> Vec<(u32, u32)> {
    let Some(&desktop) = settable.first() else {
        return Vec::new();
    };
    let mut sizes = settable.to_vec();
    sizes.sort_unstable();
    sizes.dedup();
    if max == 0 || sizes.len() <= max {
        return sizes;
    }
    let mut by_area = sizes;
    by_area.sort_unstable_by_key(|&size| Reverse((pixels(size), size)));
    by_area.truncate(max);
    if !by_area.contains(&desktop) {
        by_area.pop();
        by_area.push(desktop);
    }
    by_area.sort_unstable();
    by_area
}

/// The refresh rate a Win32 mode means: its own, or `fallback` for Win32's "default" of 0 or 1.
///
/// `EnumDisplaySettings` reports 0 or 1 for a display whose rate it does not
/// know; neither is a rate a game can ask for.
#[must_use]
pub const fn effective_refresh(hz: u32, fallback: u32) -> u32 {
    if hz > 1 { hz } else { fallback }
}

/// The display mode a fullscreen device reports for `pp` on a desktop at `desktop_hz`.
///
/// A fullscreen device owns the mode, so the back-buffer size is the current
/// mode. The refresh rate is the requested one, or `desktop_hz` for a
/// request of 0 or 1, which Win32 reads as "any" ([`effective_refresh`]): a
/// reported rate of 1 would pace a divided presentation interval at 1 fps.
#[must_use]
pub const fn fullscreen_display_mode(
    pp: &D3DPRESENT_PARAMETERS,
    desktop_hz: u32,
) -> D3DDISPLAYMODE {
    D3DDISPLAYMODE {
        width: pp.back_buffer_width,
        height: pp.back_buffer_height,
        refresh_rate: effective_refresh(pp.full_screen_refresh_rate_in_hz, desktop_hz),
        format: D3DFMT_X8R8G8B8,
    }
}

/// The modes the adapter reads from Win32's list at the desktop's colour depth.
///
/// Each listed `((width, height), refresh_hz)` with its rate passed through
/// [`effective_refresh`] against the desktop's rate, followed by the desktop
/// mode itself, which a display that lists its own size only at other rates
/// would otherwise leave out. Unsorted and possibly repeated; [`served_modes`]
/// orders and dedups.
#[must_use]
pub fn listed_modes(
    listed: impl IntoIterator<Item = ((u32, u32), u32)>,
    desktop: ((u32, u32), u32),
) -> Vec<((u32, u32), u32)> {
    let (_, desktop_hz) = desktop;
    listed
        .into_iter()
        .map(|(size, hz)| (size, effective_refresh(hz, desktop_hz)))
        .chain(core::iter::once(desktop))
        .collect()
}

/// The modes `EnumAdapterModes` serves: every listed refresh rate of each served size.
///
/// `modes` is the Win32 list as `((width, height), refresh_hz)` at the
/// desktop's colour depth. Each mode whose size is in `served` is kept once,
/// ordered by width, then height, then refresh rate, lowest first, so each
/// size's rates sit together the way a driver lists them.
#[must_use]
pub fn served_modes(
    modes: impl IntoIterator<Item = ((u32, u32), u32)>,
    served: &[(u32, u32)],
) -> Vec<((u32, u32), u32)> {
    let mut kept: Vec<((u32, u32), u32)> = modes
        .into_iter()
        .filter(|(size, _)| served.contains(size))
        .collect();
    kept.sort_unstable();
    kept.dedup();
    kept
}

/// The positions in a mode list of the modes whose size is served.
///
/// The list a game enumerates through `EnumDisplaySettings` is user32's,
/// every depth and refresh rate of every size; the positions returned are
/// those of the modes at a size in `served`, in the list's own order, so a
/// game walking indices 0.. sees the served sizes and nothing else.
#[must_use]
pub fn served_mode_indices(
    sizes: impl IntoIterator<Item = (u32, u32)>,
    served: &[(u32, u32)],
) -> Vec<u32> {
    sizes
        .into_iter()
        .enumerate()
        .filter(|(_, size)| served.contains(size))
        .filter_map(|(index, _)| u32::try_from(index).ok())
        .collect()
}

/// Whether `size` is no larger than `bound` on either axis.
const fn fits_within(size: (u32, u32), bound: (u32, u32)) -> bool {
    size.0 <= bound.0 && size.1 <= bound.1
}

/// Whether `size` fits `panel`, which places no constraint while a dimension of it is 0.
const fn fits_panel(size: (u32, u32), panel: (u32, u32)) -> bool {
    panel.0 == 0 || panel.1 == 0 || fits_within(size, panel)
}

fn pixels((w, h): (u32, u32)) -> u64 {
    u64::from(w) * u64::from(h)
}

/// Which `ChangeDisplaySettingsW` call a [`ModeSetAttempt`] line is for.
enum AttemptKind {
    /// A fullscreen device's mode, `CDS_FULLSCREEN`.
    Fullscreen,
    /// The registry mode put back, a null mode with no flags.
    Registry,
    /// A rejected windowed `Reset` putting the fullscreen mode back, `CDS_FULLSCREEN`.
    Rollback,
}
