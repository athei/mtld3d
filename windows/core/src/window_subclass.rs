//! Which devices share a window's subclass, and the procedure it replaced.
//!
//! D3D9 allows several devices on one window, and each device hooks the window
//! procedure of the window it presents into. Only the first device on a window
//! installs the hook; a later one joins it, because replacing the procedure a
//! second time would store the hook itself as the procedure to forward to, and
//! every message would then call the hook again until the stack overflows.
//! Messages go to the first device still registered, and the window gets its
//! own procedure back when the last device leaves, in whichever order they go.
//! A device the application released but still holds a texture of lives on
//! beside its successor; it yields the window's messages to the others.
//!
//! The procedure goes back only while the hook is still the window's
//! procedure. When the application has put a procedure of its own on top of
//! the hook, that procedure forwards to the hook, and restoring the original
//! would cut it out of the chain. The window then keeps its entry with no
//! device: the hook still forwards every message to the original, a device
//! that comes back joins the entry without installing again, and the window's
//! destruction drops it.

use rustc_hash::FxHashMap;

/// The subclassed windows, by `HWND`, each with the devices registered on it.
///
/// Windows and devices are addresses widened to `usize`: the map only compares
/// them, and the caller owns what they point at.
#[derive(Default)]
pub struct WindowSubclasses {
    windows: FxHashMap<usize, Subclass>,
}

/// One window's hook: the procedure it replaced and the devices sharing it.
///
/// An entry with no device is a hook whose restore was refused: it forwards
/// to `original` until a device joins it again or the window is destroyed.
struct Subclass {
    /// The procedure the hook forwards to, which the last device puts back.
    original: usize,
    /// Registered devices, oldest first; the first that has not yielded receives the messages.
    devices: Vec<usize>,
    /// Those of `devices` that yielded the messages; see [`WindowSubclasses::yield_to_others`].
    yielded: Vec<usize>,
    /// Calls of the hook on this window that have not returned yet.
    ///
    /// A message the game's procedure handles can send the window further
    /// messages before it returns, each of which runs the hook again inside
    /// the first call; zero means no message is being dispatched. Calls with
    /// no device to route to are counted too, so a device that joins during
    /// a dispatch sees its outermost call.
    depth: u32,
    /// The device to tell once the outermost hook call on this window has returned.
    held_until_dispatch_ends: Option<usize>,
}

/// Where a hook call on a window the registry knows goes.
#[derive(Debug, PartialEq, Eq)]
pub enum Route {
    /// `device` handles the message, then the hook forwards to `original`.
    Device { device: usize, original: usize },
    /// No device is left on the window; the hook forwards to `original` alone.
    Orphan { original: usize },
}

/// What [`WindowSubclasses::register`] did.
#[derive(Debug, PartialEq, Eq)]
pub enum Registered {
    /// The window had no entry; the hook was installed on it.
    Installed,
    /// The window's entry had devices, and the device shares their hook.
    Joined,
    /// The window's entry had no device after a refused restore, and the device took it over.
    ///
    /// The hook was not the window's procedure when the restore was refused,
    /// so it reaches the device only while the procedure on top of it still
    /// forwards to it.
    Rejoined,
}

/// What [`WindowSubclasses::unregister`] did.
#[derive(Debug, PartialEq, Eq)]
pub enum Unregistered {
    /// The device was not registered on the window; nothing changed.
    NotRegistered,
    /// Other devices stay on the window, and the hook with them.
    Shared,
    /// The last device left and the window has its own procedure back.
    Restored,
    /// The last device left, the restore was refused, and the entry stays with no device.
    Orphaned,
}

/// What the last device leaving a window does with the window's procedure.
#[derive(Debug, PartialEq, Eq)]
pub enum RestoreAction {
    /// The entry goes and the procedure is left as it is.
    Drop,
    /// The entry stays with no device, and the procedure is left as it is.
    Keep,
    /// The original goes back through the call of the kind `ansi` names; the entry goes.
    Put { ansi: bool },
}

impl RestoreAction {
    /// Whether the entry goes: what [`WindowSubclasses::unregister`]'s `restore` returns.
    #[must_use]
    pub const fn drops_entry(&self) -> bool {
        !matches!(self, Self::Keep)
    }
}

/// What the last device leaving a window does, from what the window reads back.
///
/// `alive` is whether the window still exists, `hook_kind` the kind the hook
/// is the window's current procedure as (`true` for ANSI; `None` when it is
/// not the current procedure), and `original` the procedure the hook replaced.
///
/// - A window that no longer exists runs nothing more. Its entry goes, or a
///   later window given the same handle value would join it without
///   installing the hook.
/// - An install that failed stored 0 and left the procedure alone, so there
///   is nothing to put back and nothing to keep.
/// - A hook that is not the current procedure sits under one the application
///   installed, which forwards to it; putting the original back would cut
///   that procedure out of the chain, so the entry stays and keeps forwarding.
/// - Otherwise the original goes back through the call of the kind the hook
///   was installed as, the kind its value was handed out in.
#[must_use]
pub const fn restore_action(
    alive: bool,
    hook_kind: Option<bool>,
    original: usize,
) -> RestoreAction {
    if !alive || original == 0 {
        return RestoreAction::Drop;
    }
    match hook_kind {
        Some(ansi) => RestoreAction::Put { ansi },
        None => RestoreAction::Keep,
    }
}

impl WindowSubclasses {
    /// Register `device` on `window`, installing the hook on a window the registry does not know.
    ///
    /// `install` runs only for a window with no entry. It replaces the window
    /// procedure and returns the one it replaced, which the hook then forwards
    /// to. A window whose entry has devices, or none after a refused restore,
    /// still runs the hook, so the device joins it. A device already
    /// registered on the window is left where it is.
    pub fn register(
        &mut self,
        window: usize,
        device: usize,
        install: impl FnOnce() -> usize,
    ) -> Registered {
        if let Some(subclass) = self.windows.get_mut(&window) {
            if subclass.devices.is_empty() {
                subclass.devices.push(device);
                return Registered::Rejoined;
            }
            if !subclass.devices.contains(&device) {
                subclass.devices.push(device);
            }
            return Registered::Joined;
        }
        let original = install();
        self.windows.insert(
            window,
            Subclass {
                original,
                devices: vec![device],
                yielded: Vec::new(),
                depth: 0,
                held_until_dispatch_ends: None,
            },
        );
        Registered::Installed
    }

    /// Unregister `device` from `window`, restoring the procedure when it was the last device.
    ///
    /// `restore` runs only when no device is left on the window, with the
    /// procedure the first device's hook replaced. It returns `true` when the
    /// window no longer runs the hook, and the entry goes; `false` keeps the
    /// entry with no device, so the hook still finds the procedure it forwards
    /// to, and the next device to leave the window tries the restore again.
    pub fn unregister(
        &mut self,
        window: usize,
        device: usize,
        restore: impl FnOnce(usize) -> bool,
    ) -> Unregistered {
        let Some(subclass) = self.windows.get_mut(&window) else {
            return Unregistered::NotRegistered;
        };
        let Some(index) = subclass
            .devices
            .iter()
            .position(|&registered| registered == device)
        else {
            return Unregistered::NotRegistered;
        };
        subclass.devices.remove(index);
        subclass.yielded.retain(|&yielded| yielded != device);
        if !subclass.devices.is_empty() {
            return Unregistered::Shared;
        }
        if !restore(subclass.original) {
            return Unregistered::Orphaned;
        }
        self.windows.remove(&window);
        Unregistered::Restored
    }

    /// Let every other device on `window`, one that joins later included, go ahead of `device`.
    ///
    /// Alone on the window, `device` still receives the messages. A device
    /// that is not registered on it changes nothing.
    pub fn yield_to_others(&mut self, window: usize, device: usize) {
        if let Some(subclass) = self.windows.get_mut(&window)
            && subclass.devices.contains(&device)
            && !subclass.yielded.contains(&device)
        {
            subclass.yielded.push(device);
        }
    }

    /// Where a message on `window` goes; `None` for a window the registry does not know.
    #[must_use]
    pub fn route(&self, window: usize) -> Option<Route> {
        let subclass = self.windows.get(&window)?;
        let original = subclass.original;
        let receiver = subclass
            .devices
            .iter()
            .find(|device| !subclass.yielded.contains(device))
            .or_else(|| subclass.devices.first());
        Some(match receiver {
            Some(&device) => Route::Device { device, original },
            None => Route::Orphan { original },
        })
    }

    /// [`Self::route`] for a hook call that starts on `window`, counted until [`Self::leave`].
    ///
    /// `None` for a window the registry does not know, and then nothing is
    /// counted and the call has no [`Self::leave`] to make.
    pub fn enter(&mut self, window: usize) -> Option<Route> {
        let route = self.route(window)?;
        let subclass = self.windows.get_mut(&window)?;
        subclass.depth = subclass.depth.saturating_add(1);
        Some(route)
    }

    /// Have the running outermost hook call on `window` name `device` when it returns.
    ///
    /// A window the registry does not know keeps nothing. A later hold in the
    /// same dispatch replaces an earlier one.
    pub fn hold_until_dispatch_ends(&mut self, window: usize, device: usize) {
        if let Some(subclass) = self.windows.get_mut(&window) {
            subclass.held_until_dispatch_ends = Some(device);
        }
    }

    /// Count a hook call on `window` that [`Self::enter`] counted as returned.
    ///
    /// When it was the outermost one, returns the device the dispatch was
    /// held for, if that device is still registered on the window. `None`
    /// for a nested call, a dispatch nothing held, and a window the registry
    /// no longer knows: a window whose procedure was restored, or which was
    /// destroyed, drops its count with its entry.
    pub fn leave(&mut self, window: usize) -> Option<usize> {
        let subclass = self.windows.get_mut(&window)?;
        subclass.depth = subclass.depth.saturating_sub(1);
        if subclass.depth > 0 {
            return None;
        }
        let device = subclass.held_until_dispatch_ends.take()?;
        subclass.devices.contains(&device).then_some(device)
    }

    /// Drop `window`'s entry, devices and all, once the window is destroyed.
    ///
    /// No message reaches a window after its destruction, so the entry routes
    /// nothing more, and a later window given the same `HWND` value has to
    /// install the hook rather than join a stale entry. Returns the device a
    /// dispatch still running on the window was held for, if that device is
    /// still registered, since that dispatch's [`Self::leave`] will find no
    /// entry. A device registered on the window leaves it later as
    /// [`Unregistered::NotRegistered`].
    pub fn forget(&mut self, window: usize) -> Option<usize> {
        let subclass = self.windows.remove(&window)?;
        let device = subclass.held_until_dispatch_ends?;
        subclass.devices.contains(&device).then_some(device)
    }

    /// Every device registered on `window`, oldest first; empty for a window no device holds.
    ///
    /// For what concerns each device on the window rather than the one that
    /// receives its messages.
    #[must_use]
    pub fn devices_on(&self, window: usize) -> &[usize] {
        self.windows
            .get(&window)
            .map_or(&[], |subclass| subclass.devices.as_slice())
    }
}

#[cfg(test)]
mod tests;
