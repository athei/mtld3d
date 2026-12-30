//! One library per shader body, whatever number of shader keys emit it.
//!
//! Two shader keys can emit the same code: a key can hash state the code does
//! not read, and two DXSO programs can differ only in tokens the parser
//! skips. A [`BodyTable`] maps each body to the one build made from it, so the
//! second key reuses the first key's library, and with its function the
//! pipelines built from it. An encoder and its compile workers share one
//! table. The table owns every handle it holds; the encoder's per-key indices
//! route to those handles without owning them.
//!
//! A thread that claims a body another thread is building waits on the
//! table's condition variable until that build ends. The lock is held for a
//! lookup or an update, never across a build, so a builder never waits for
//! another thread.

use std::{
    collections::hash_map::Entry,
    sync::{
        Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::{LOG_TARGET, ids::BodyId};

/// The shader bodies one encoder holds or is building, by body id.
///
/// `H` is the handle pair a build makes. A body is identified by its id and
/// the byte length of its code; other code under one id is a collision
/// and is built apart from the first (`Claim::Collision`).
pub struct BodyTable<H: Copy> {
    state: Mutex<TableState<H>>,
    /// Woken whenever a build ends, for the threads waiting on a body.
    settled: Condvar,
    /// How many handle pairs the table holds, readable without the lock.
    ///
    /// Written only under the lock, with the change it counts, so it never
    /// counts a handle pair a drain already took or misses one it left.
    held: AtomicUsize,
}

impl<H: Copy> Default for BodyTable<H> {
    fn default() -> Self {
        Self::new()
    }
}

impl<H: Copy> BodyTable<H> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(TableState {
                bodies: FxHashMap::with_hasher(FxBuildHasher),
                unshared: Vec::new(),
            }),
            settled: Condvar::new(),
            held: AtomicUsize::new(0),
        }
    }

    /// The body `id` whose code is `len` bytes: built, failed, to build, or a collision.
    ///
    /// Blocks while another thread builds the body, and answers what that
    /// build left. Only a thread inside a build holds a [`BuildGuard`], and a
    /// build waits for no other thread, so every wait ends.
    pub fn claim(&self, id: BodyId, len: usize) -> Claim<'_, H> {
        let mut state = self.lock();
        loop {
            let Some(body) = state.bodies.get(&id) else {
                state.bodies.insert(
                    id,
                    Body {
                        len,
                        state: BodyState::Building,
                    },
                );
                return Claim::Build(BuildGuard {
                    table: self,
                    id,
                    settled: false,
                });
            };
            if body.len != len {
                let held = body.len;
                drop(state);
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "shader body {id:x}: code of {len} bytes has the id of code of {held} bytes; \
                     it builds a library of its own"
                );
                return Claim::Collision;
            }
            match body.state {
                BodyState::Ready(handles) => return Claim::Ready(handles),
                BodyState::Failed => return Claim::Failed,
                BodyState::Building => {}
            }
            state = self
                .settled
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Take ownership of a build no body answers for, the build of a collision.
    pub fn keep_unshared(&self, handles: H) {
        let mut state = self.lock();
        state.unshared.push(handles);
        self.held.fetch_add(1, Ordering::Relaxed);
        drop(state);
    }

    /// Take ownership of everything `other` built, so later claims of its bodies answer `Ready`.
    ///
    /// For the table of the pre-warm. Its failed bodies are left out, so a
    /// later claim of one builds it again.
    pub fn absorb(&self, other: Self) {
        let TableState { bodies, unshared } = other
            .state
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        for (id, body) in bodies {
            if let BodyState::Ready(handles) = body.state {
                self.adopt_ready(id, body.len, handles);
            }
        }
        for handles in unshared {
            self.keep_unshared(handles);
        }
    }

    /// Take ownership of a body built elsewhere.
    ///
    /// An id already present keeps its entry and the handles are kept as
    /// unshared, so the table still owns them.
    fn adopt_ready(&self, id: BodyId, len: usize, handles: H) {
        let mut state = self.lock();
        if let Entry::Vacant(slot) = state.bodies.entry(id) {
            slot.insert(Body {
                len,
                state: BodyState::Ready(handles),
            });
        } else {
            state.unshared.push(handles);
        }
        self.held.fetch_add(1, Ordering::Relaxed);
        drop(state);
    }

    /// Forget every failed build, so the next claim of such a body builds it again.
    pub fn forget_failures(&self) {
        self.lock()
            .bodies
            .retain(|_, body| !matches!(body.state, BodyState::Failed));
    }

    /// Hand back every handle pair the table owns, each once, and leave the table empty.
    ///
    /// For teardown, which joins every thread that builds before it drains,
    /// so the drain sees every build. A build that ends after a drain is kept
    /// as unshared and a later drain returns it.
    pub fn drain_ready(&self) -> Vec<H> {
        let mut state = self.lock();
        let mut handles = core::mem::take(&mut state.unshared);
        handles.extend(
            state
                .bodies
                .drain()
                .filter_map(|(_, body)| match body.state {
                    BodyState::Ready(handles) => Some(handles),
                    BodyState::Building | BodyState::Failed => None,
                }),
        );
        self.held.store(0, Ordering::Relaxed);
        drop(state);
        handles
    }

    /// How many handle pairs the table owns: the libraries its encoder holds.
    ///
    /// Every body built or adopted, and every handle pair kept as unshared:
    /// a collision's build, a pre-warmed body whose id was already held, a
    /// build whose entry was gone when it ended. Without the last two, that
    /// is one per distinct body.
    pub fn ready_count(&self) -> usize {
        self.held.load(Ordering::Relaxed)
    }

    /// Record the end of the build of `id`, and wake its waiters.
    ///
    /// The built handles go to the body's entry while it is still building.
    /// An entry a drain took, or another build of the same id settled first,
    /// cannot take them, so they are kept as unshared and still released once.
    fn settle(&self, id: BodyId, built: Option<H>) {
        let mut state = self.lock();
        match state.bodies.get_mut(&id) {
            Some(body) if matches!(body.state, BodyState::Building) => {
                body.state = built.map_or(BodyState::Failed, BodyState::Ready);
            }
            _ => {
                if let Some(handles) = built {
                    state.unshared.push(handles);
                }
            }
        }
        if built.is_some() {
            self.held.fetch_add(1, Ordering::Relaxed);
        }
        drop(state);
        self.settled.notify_all();
    }

    fn lock(&self) -> MutexGuard<'_, TableState<H>> {
        // Nothing panics while holding the lock (the builds run outside it),
        // and a panic aborts the process anyway, so a poisoned guard still
        // holds a consistent table.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// How [`library_for`] got a key its library, which decides what the compile counters record.
pub enum LibraryOrigin {
    /// This call built the library.
    Compiled,
    /// Another key of the same body had built it.
    Shared,
    /// This call's build failed.
    Failed,
    /// Another key of the same body had failed to build it.
    SharedFailure,
}

/// The library of the body `id` whose code is `len` bytes, calling `compile` only for a new body.
///
/// A body built before answers without a build, a body another thread is
/// building waits for that build, and a failed body answers `None`. A
/// collision is built apart and its success kept unshared, so the table
/// owns every handle pair `compile` returns.
pub fn library_for<H: Copy>(
    bodies: &BodyTable<H>,
    id: BodyId,
    len: usize,
    compile: impl FnOnce() -> Option<H>,
) -> (Option<H>, LibraryOrigin) {
    let compiled = match bodies.claim(id, len) {
        Claim::Ready(handles) => return (Some(handles), LibraryOrigin::Shared),
        Claim::Failed => return (None, LibraryOrigin::SharedFailure),
        Claim::Build(guard) => {
            let compiled = compile();
            guard.finish(compiled);
            compiled
        }
        Claim::Collision => {
            let compiled = compile();
            if let Some(handles) = compiled {
                bodies.keep_unshared(handles);
            }
            compiled
        }
    };
    let origin = if compiled.is_some() {
        LibraryOrigin::Compiled
    } else {
        LibraryOrigin::Failed
    };
    (compiled, origin)
}

/// What [`BodyTable::claim`] answers for one body.
pub enum Claim<'a, H: Copy> {
    /// Built before; the table owns the handles.
    Ready(H),
    /// Its build failed, and it is not built again until [`BodyTable::forget_failures`].
    Failed,
    /// No thread has built it: the caller builds it and hands the result to the guard.
    Build(BuildGuard<'a, H>),
    /// The id names code of another length.
    ///
    /// The caller builds its own code without the table and hands a success
    /// to [`BodyTable::keep_unshared`], so the table still owns it.
    Collision,
}

/// The claim of one body's build; the body's waiters wake when it ends.
///
/// Dropping the guard without [`Self::finish`] records the build as failed,
/// so a build that ends early on any path still releases its waiters.
pub struct BuildGuard<'a, H: Copy> {
    table: &'a BodyTable<H>,
    id: BodyId,
    /// Set by `finish`, so the drop records nothing more.
    settled: bool,
}

impl<H: Copy> BuildGuard<'_, H> {
    /// Record what the build made, `None` for a failure, and wake the body's waiters.
    pub fn finish(mut self, built: Option<H>) {
        self.settled = true;
        self.table.settle(self.id, built);
    }
}

impl<H: Copy> Drop for BuildGuard<'_, H> {
    fn drop(&mut self) {
        if !self.settled {
            self.table.settle(self.id, None);
        }
    }
}

struct TableState<H> {
    bodies: FxHashMap<BodyId, Body<H>>,
    /// Handle pairs built for code whose id code of another length holds.
    unshared: Vec<H>,
}

struct Body<H> {
    /// Byte length of the body's code, compared on every claim.
    len: usize,
    state: BodyState<H>,
}

enum BodyState<H> {
    Building,
    Ready(H),
    Failed,
}

#[cfg(test)]
mod tests;
