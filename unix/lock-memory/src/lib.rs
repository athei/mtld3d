//! Lock memory from address space a native host supplies.
//!
//! A statically recompiled 32-bit game needs the pointers `Lock` returns
//! inside its 4 GiB guest window. The native build's `mtld3d_set_lock_memory_source`
//! export hands this crate the host's `reserve` callback, and [`LockHeap`]
//! then serves every page box `d3d9` allocates from a second snmalloc
//! instance whose address space comes from that callback. The rest of the
//! library's heap stays on the global allocator.
//!
//! The instance is C++ (`src/heap.cc`), built against the headers of the
//! snmalloc-sys the global allocator comes from, with snmalloc's namespace
//! renamed so the two copies share no symbol.

mod heap;

pub use heap::{LockHeap, Reserve, has_source, seal, set_source};
