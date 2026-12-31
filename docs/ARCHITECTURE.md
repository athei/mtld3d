# Architecture

mtld3d is a Wine-side translation layer that ships a D3D9 implementation backed by Metal. The runtime is split across three linkage units that meet at the Wine PE/Unix boundary.

```
test.exe → d3d9.dll → mtld3d.dll → mtld3d.so
(i386 PE)  (i386 PE)  (i386 PE)  (Mach-O arm64)

test.exe → d3d9.dll → mtld3d.dll → mtld3d.so
(x64 PE)   (ARM64X)   (ARM64X)   (Mach-O arm64)
```

The PE column is fixed by the game; the `.so` follows the arch of the Wine build that loads it (Wine resolves unix libraries out of `lib/wine/<cpu>-unix`), and mtld3d's Wine build runs only under an arm64 Wine, so it is built and shipped for `aarch64-apple-darwin`. The arm64 Wine translates the x86 code of the PE side itself (FEX).

An x64 game loads `d3d9.dll` and `mtld3d.dll` as ARM64X images, the form an arm64 Wine keeps its own builtins in under `lib/wine/aarch64-windows`: one image with an ARM64EC half, which an x64 process runs as native code beside the emulated code of the game, and an ARM64 half for arm64 processes. A 32-bit game loads the i386 chain. Every PE image links llvm-mingw's CRT rather than MSVC's: `windows-i686` and `windows-arm64x` in the Makefile say what that takes for the DLLs, and `windows/tests/build.rs` for the end-to-end test executables.

- `d3d9.dll`: D3D9 API implementation. COM vtables, caps, state management
  and application-facing memory. Calls the native runtime through its internal
  `unix_call` caller stub (`windows/d3d9/src/unix_call.rs`).
- `d3d8.dll`: the D3D8 frontend, i686 only on the PE side; the native build
  links the same crate into `libd3d9.dylib`, which exports `Direct3DCreate8`.
  The two builds differ only in the function the crate's `create8` is
  handed to make its `IDirect3D9`: `d3d8.dll` passes the `Direct3DCreate9`
  it imports from `d3d9.dll`, `libd3d9.dylib` its own. Each D3D8 object wraps an
  object of that D3D9, reached through its ordinary vtables, and keeps its
  wrapper in the D3D9 object's private data so a D3D9 getter maps back to
  the same D3D8 interface. What D3D8 keeps that
  D3D9 does not (the vertex-shader handles, the base vertex index of
  `SetIndices`, D3D8's state-block contents, `CopyRects` routed by pool)
  lives on the D3D8 device; the translations themselves are pure functions
  in `mtld3d_core::d3d8`. What the public interface cannot give it comes
  through `IMtld3dPrivate`, an interface of mtld3d's own that the D3D9
  device and its child objects answer in `QueryInterface`
  (`windows/d3d9/src/private_interface.rs`), so `d3d9.dll`'s export table
  stays Windows' own: whether a `Reset` was refused for the resources the
  app still holds (`D3DERR_DEVICELOST` in D3D8, `D3DERR_INVALIDCALL` in D3D9
  like any other refusal), entering and leaving the API lock that covers
  an object (§Threading model), a read-only lock of a surface whatever
  its pool and usage, through which `CopyRects` reads back a texture level
  of a format no render target takes, where D3D9 locks a DEFAULT-pool level
  only with `D3DUSAGE_DYNAMIC`, and creating D3D8's image surface, a
  system-memory plain in any format the scratch pool takes (ATI2, which
  D3D9 makes in the scratch pool alone). A `d3d9.dll` that is not mtld3d's
  answers `E_NOINTERFACE`, and D3D9's answers pass on as they are. Natively
  the frontend asks the same interface of the same objects. It renders
  nothing; in `d3d8.dll` its only `unix_call` writes its log lines, and
  natively it logs through the library's own logger.
- `mtld3d-hookable`: the `hookable_export!` macro both DLL crates declare
  their exports with (`docs/CONVENTIONS.md` §DLL exports).
- `mtld3d.dll` — PE shim. Links winecrt0, owns Wine unix-call globals, exports `mtld3d_unix_call()`. Forwards every cross-boundary call from `d3d9.dll` into `mtld3d.so`.
- `mtld3d.so`: native macOS runtime. Owns Metal integration and is the preferred
  home for deferred D3D9 translation, encoding, compilation, caching and submission.
- `mtld3d-core`: host-testable Rust logic linked into both runtimes.
- `shared` — PE↔Unix wire-format definitions plus cross-linkage-unit helpers.
- `types` — D3D9 type definitions (vtables, caps structs) shared between d3d9 and tests.

## Runtime placement policy

Run as much work as possible on the Unix side, provided matched measurements
show no performance regression. D3D9 knowledge is not restricted to PE code.
The Unix runtime executes in the architecture of the Wine host, independently
of the game's PE architecture. Storage private to Unix need not occupy the
32-bit guest address space.

Keep COM entry points, application-visible object semantics, Win32 integration
and the state capture needed by API calls on the PE side. Keep those calls
cheap: moving work to Unix must not add per-draw crossings, repeated data copies
or waits that serialize the API, encoder, submit and presenter stages. Prefer
one batched handoff for an ordinary frame. Lifecycle operations, synchronous
readbacks, mid-frame flushes and other operations with synchronous API results
retain explicit control paths.

Allocate and release private native caches, command storage and worker state
in the Unix runtime. Memory dereferenced by PE code or returned to the game
must remain guest-addressable. Each cross-boundary reference has an explicit
owner and lifetime; sharing an address does not transfer allocator ownership.
Deferred work crosses as data with a fixed layout, never as a Rust closure,
trait object, function pointer or owning collection from the other runtime.

Both runtimes allocate through snmalloc, each with its own copy as the Rust
global allocator: `d3d9.dll` on the PE side, `mtld3d.so` on the Unix side. The
two lockfiles resolve the same snmalloc-rs and snmalloc-sys version, and
`make upgrade` and `make upgrade-incompat` keep the unix lock on it by moving
both together. The windows workspace's `snmalloc_drift` tests, on the host
and in the PE end-to-end suite, catch a bump that changes the allocator's
shape; the unix workspace has none of its own. Neither frees a block the other
allocated, as the ownership rule above requires. snmalloc replaces only Rust's
allocation calls, not `malloc` and `free`, so memory the system frameworks
allocate is still freed through them. The Unix side does not use the macOS
default allocator: it costs the encoder about 5.5 microseconds per packet more
than snmalloc in a matched streaming comparison.

Placement changes preserve bounded queue capacity, ordering, cancellation,
resource retirement and per-device isolation. The threading sections below
describe the implemented path. Performance acceptance follows the matched A/B procedure
in [`CONTRIBUTING.md`](../CONTRIBUTING.md#benchmarks), including API cost,
frame time, compilation stalls and memory pressure.

## Workspaces and crates

Two Cargo workspaces, one per target platform: `windows/` builds the PE side as static libraries the Makefile links into the DLLs, for `i686-pc-windows-msvc` and for `aarch64-pc-windows-msvc` and `arm64ec-pc-windows-msvc`, the two halves of the ARM64X images, and the end-to-end test executables for `i686-pc-windows-msvc`, `x86_64-pc-windows-msvc` and `aarch64-pc-windows-msvc`, and, under `MTLD3D_NATIVE_D3D`, the native `libd3d9.dylib` and the end-to-end suite's `e2e` executable for `aarch64-apple-darwin`, which `test-e2e-native-d3d` runs against it; `unix/` builds the Mach-O side for `aarch64-apple-darwin`, which is also the native test target. Open each in its own editor window for rust-analyzer to work; for `windows/`, rust-analyzer needs the environment [`BUILDING.md`](BUILDING.md#cargo-outside-the-makefile) lists.

| Crate               | Workspace  | Output                                                 |
|---------------------|------------|--------------------------------------------------------|
| `d3d9`              | `windows/` | `d3d9.dll`, or the native `libd3d9.dylib`              |
| `mtld3d`            | `windows/` | `mtld3d.dll`, the shim                                 |
| `d3d8`              | `windows/` | i686 `d3d8.dll`, or linked into `libd3d9.dylib`        |
| `mtld3d-core`       | `windows/` | rlib linked into `d3d9.dll`, `d3d8.dll` and `mtld3d.so` |
| `mtld3d-hookable`   | `windows/` | the `hookable_export!` macro, used by `d3d9.dll` and `d3d8.dll` |
| `mtld3d-types`      | `windows/` | rlib, D3D9 and D3D8 type definitions shared with the tests |
| `mtld3d-tests`      | `windows/` | the end-to-end suite, PE and native                    |
| `mtld3d-unix`       | `unix/`    | `mtld3d.so`                                            |
| `mtld3d-shared`     | `unix/`    | rlib shared by `d3d9.dll`, `mtld3d.dll` and `mtld3d.so` |
| `mtld3d-conformance`| `unix/`    | the conformance runner                                 |
| `mtld3d-lock-memory`| `unix/`    | rlib with the C++ `heap.cc`, linked into the native `libd3d9.dylib` only |

`mtld3d-core` holds every platform-independent helper (DXSO to MSL and AIR emission, the render-pass state machine, the slab allocator, format / FVF / vertex-decl / dirty-rect math, fixed-function state) and compiles for the macOS host as well as PE, so `cargo test -p mtld3d-core --target aarch64-apple-darwin` runs its unit tests natively instead of through Wine.

`mtld3d-shared` is the crate every linkage unit depends on, primarily for the PE/Unix wire format: the fixed frame records (`command_header`, `encoder_wire`, `encoder_protocol`), the `Thunks` enum, param structs and typed `mtl::` wire values. It also defines the `Command` struct the native encoder builds for the submit thread, which does not cross the boundary. Pure data and pure-Rust helpers only, no FFI and no `#[link]`, so both workspaces can depend on it cleanly. There are two Windows-only exceptions: the Win32 FFI that maps the crash breadcrumb's file under `cfg(mtld3d_crumb)` (`unix/shared/src/crumb.rs`), and the symbols of MSVC's static CRT that the PE images need and llvm-mingw's CRT lacks (the `type_info` vtable, `_fltused`, `_tls_array` and `_chkstk`), which live here because this is the one crate every PE image builds (`unix/shared/src/msvc_crt.rs`). The internal crates are path dependencies and are not published to crates.io.

## The native build

A native build links `d3d9` and the unix side into one `libd3d9.dylib` for a macOS host, without Wine. `d3d9` takes `platform/native.rs` in place of `platform/win32.rs`. The unix side takes `macdrv/native.rs` in place of `macdrv/wine.rs`, by the one `cfg(native_d3d)` in `metal/macdrv.rs`.

The application passes an `NSView*` where Wine passes an `HWND`, and the attach adds a subview backed by a `CAMetalLayer` that `AppKit`'s autoresizing keeps at the view's bounds; [`NATIVE.md`](../NATIVE.md#the-device-window) states the host's side of that. A change of the subview's frame stands in for `WM_SIZE`, and a change of the window's backing scale reaches the device once the periodic reconciliation has seen it; [`NATIVE.md`](../NATIVE.md#back-buffer-size) says what the back buffer then does.

The native build does its `AppKit` work on the main thread (`docs/CONVENTIONS.md`) and waits for it; [`NATIVE.md`](../NATIVE.md#threads) lists the calls that make that hop from another thread and what that asks of the host's main thread. `Present` makes none: the main-thread observers that see the view's size change put the size in pixels in the device's request word with the bit that asks for the resize. `CreateDevice` and a `Reset` onto another view compare the view's size after the attach with the one they read before it, and ask for a resize when the two differ.

The D3D9 cursor is an `NSCursor` that claims the metal subview through an `NSTrackingArea` with `CursorUpdate`, whose owner is the cursor itself (`platform/native/cursor/appkit.rs`): `AppKit` sends it `cursorUpdate:` when the pointer enters the view, and it sets itself; on leaving the view `AppKit` puts the arrow back. The area's options include `ActiveInActiveApp`, the widest activity option that still gets cursor updates, but `AppKit` resolves cursors only for the key window: over a device window that is not key the host's cursor shows. A hidden cursor is a 1x1 transparent one, and the cursor outside the view stays `AppKit`'s and the host's. Three calls ask for a refresh, each on the API thread. `SetCursorProperties` builds the bitmap, upscaled as under Wine and premultiplied; `ShowCursor` picks between it and the blank; a `Present` that reads a new published backing scale rebuilds the bitmap at the new upscale, or under a fixed `cursor.scale` asks again for the unchanged cursor, whose size in points the backing scale sets. Each writes what it wants into the device's `ViewCursor` and queues one asynchronous refresh, coalesced while one is pending (`mtld3d_core::cursor::refresh`), so none waits for the main thread. The refresh builds the `NSCursor` sized in points for the window's backing scale, swaps the tracking area, and invalidates the view's cursor rects so a pointer already resting inside gets the new cursor. The main thread's side sits behind a lock of its own that only the main thread takes, so the API thread never waits behind `AppKit` work. A tracking area holds its owner weakly, so the side keeps the claimed cursor alive while its area is on the view, and a detach drops the side's cursors at once: a `cursorUpdate:` still pending for a removed area then reaches no one instead of setting a cursor of a device that is gone. The attach and the detach of the cursor ride the hops `CreateDevice`, a `Reset` onto another view and the last `Release` already make; the detach takes the area off and puts the arrow up when the current cursor is the device's. The software overlay is not used: the native build sends no `SetCursorOverlay`, so the unix side's pointer watch finds no owner and never sets a cursor over this one.

A host that needs `Lock` pointers in a range of its own names a source with `mtld3d_set_lock_memory_source` before the first `Direct3DCreate9`; [`NATIVE.md`](../NATIVE.md#lock-memory) gives the host's contract. Every `PageBox` a `Lock` can return, and every read-back page of `d3d9`, then comes from a second snmalloc instance, `mtld3d-lock-memory` (`unix/lock-memory/src/heap.cc`), compiled under its own namespace with a configuration of its own; `d3d9` reads the source through `platform::lock_pages`, and a box frees to the instance it came from (`mtld3d_core::page_box::PageSource`). The copies only the encoder reads, a buffer `Unlock`'s and the texture upload-snapshot arena's, stay on the global allocator. The recycle pool parks buffer copies in a lane of their own then, with a second `memory.pageboxPoolCapMB` to itself, and a lane refuses a box of another allocator (`PageBox::is_from`), so no copy is parked where a `Lock` is served from; a build with debug assertions checks the origin of the box behind every pointer a `Lock` returns (`page_box_pool::debug_assert_lock_memory`). The instance's object range asks the host's `reserve` for address space where the global instance maps it: a buddy range whose refills are powers of two of 16 MiB or more, aligned to their length, behind a `FlagLock` rather than snmalloc's combining lock, so a refill and its `reserve` run on the allocating thread. Its commit layer only calls `madvise` on that memory. Its allocator metadata and pagemap come from `mmap`, so creating a thread's allocator, which a free can do, never calls `reserve`. The encoder's page boxes and every other allocation stay on the global allocator. The first `Direct3DCreate9` or `Direct3DCreate9Ex` seals the source, so no box exists before it is final. Under Wine `lock_pages` is always the global allocator and the crate is not linked.

## CRT calls

Every PE build calls the CRT's memory routines (`memcpy`, `memmove`, `memset`, `memcmp`) for the copies, fills and comparisons the compiler does not inline. The i686 `d3d9.dll` runs in a 32-bit process, which loads i386 builtins that the translator runs like the game's own code, so a CRT call leaves no emulated code. The ARM64X build's own code is native, and so is the arm64 Wine's ARM64X CRT it calls. The PE side writes a product and a sum where it would write `mul_add`, since no x86 PE baseline has FMA and each `mul_add` would be an `fmaf` call into the CRT (`ff_state.rs`, `process_vertices.rs`, `depth_texture.rs`). `mtld3d.dll`'s per-call path is a forward to Wine's unix-call dispatcher, which makes no CRT call, and it copies memory only while it loads.

## Threading model

The API thread (the game's calling thread) is the bottleneck and must be
unblocked fast. It records typed operations and changed draw snapshots directly
into the frame's `ScratchArena`. Commands and variable payloads share the same
64 KiB chunked bump allocator; ordinary chunks are retained for reuse after
replay. Command and external-payload cursors use the same retained chunk pool.
A region descriptor is appended only when a command region fills; external
payload allocations do not interrupt that region. `Present` hands off the
retained region table without concatenating or serializing the frame.

A native encoder thread per device receives one `SubmitEncoderFrame` handoff
for an ordinary frame through a capacity-one queue. Admission retains the PE
packet; the encoder walks aligned records in region order, borrows their typed
payloads and translates D3D9 operations into Metal commands. The PE side
starts collecting the next frame after admission. `FrameEncoder`, its caches,
command lists and private staging belong to Unix. COM pointers, Rust closures,
allocator owners and PE function pointers are never executed or destroyed by
the native worker.

A native submit thread per device replays and commits the encoder's finished
`FramePayload`, overlapping the next frame's encoding. Two payloads ping-pong
over a capacity-one work channel. Backend calls use the native dispatch
helpers directly, preserving each handler's autorelease pool without entering
Wine's PE/Unix dispatcher. Rare synchronous submits (`Reset`, mid-frame
flushes and GPU capture) first drain the submit worker and then submit inline
on the native encoder; the two paths never submit concurrently.

The encoder, submit and presenter threads, the encoder's compile workers and
the presenter's show thread (`mtld3d-show`, started with a device's first
frame under `present.clock`) are frame threads, which a frame waits on every
frame, and run at the user-interactive scheduling class; every other native
thread keeps the default class. A thread `mtld3d-unix` spawns itself starts
through `scheduling::spawn` (`unix/unix/src/scheduling.rs`), which names its
class.
The shader prewarm and its workers start in `mtld3d-core` at the default
class: the encoder waits for them once, before its first frames, not every
frame. `scheduling.rs` also owns the process's `NSProcessInfo` activity,
which keeps the process out of App Nap, timer throttling and display sleep
but changes no thread's priority. Each frame thread sets its own class as it
starts: a new pthread starts at the default class whatever its creator's,
and macOS does not raise the default-class threads of the foreground app.
The compile workers are frame threads because the encoder waits for them on
channels and condition variables, which pass no priority on.

The destroying thread (`mtld3d-destroy`, per device, `encoder/destroyer.rs`)
starts with the first large batch of retired resources and keeps the default
class, since no frame waits for it. The encoder's retention drain decides what
has retired and removes every record keyed by a handle; a batch of more than
`INLINE_HANDLES` then goes to the thread, which releases the objects, gives
their pages back and takes their bytes off the retention total, in that order.
The drain itself destroys smaller batches. Whatever their number, it also
destroys buffers over pages that go back to the encoder's recycle pool and
buffers over pages only the PE side keeps (the destination of a read-back, the
backing a rename replaced), and it does so before the batch, whose pages can be
the ones under them. At most `WAITING_HANDLES` wait for the thread; a batch over
that is destroyed inline, unless the queue is empty. The
`DrainRetiredNow` request, `Reset` and shutdown need the memory back before
they go on: they destroy what still waits themselves and wait for the batch
under way (`Destroyer::finish`), and shutdown joins the thread before the API
thread frees the counters it writes. A submission that waits for the GPU and a
wait for retired uploads do not wait for the thread: the read-back of an index
buffer's device copy needs that copy and the end of the wrapper over its pages,
which the drain has destroyed by then, and the reads of a snapshot chunk are
released on the encoder thread. A queued `GetRenderTargetData` or
`GetFrontBufferData` copy is waited for without a drain, so its destination can
go while the wrapper still waits for one; the GPU is done with it by then.
The retention cap's heavy tier follows its submission with `DrainRetiredNow`.

PE-owned packet storage is reusable after replay has stopped borrowing its
bytes. Resource leases have independent lifetimes: native wrappers and GPU
work can retain guest-addressable pages after frame replay. Device-local
pooled mailbox pairs report acquisition and final release. Publication state
is `AtomicU32`; a separate aligned `AtomicU64` intrusive queue carries fixed-width
addresses. Producers never wait for queue capacity. A frame packet's replay
completion rides the same queue, so an empty queue means nothing has finished
since the last drain. The API maintains once per `Present`, before the next
frame records, and skips the pass without a lock while the queue is empty. A
submission that waits (a mid-frame flush, the retention tier) maintains again
before it returns, so what native code released is freed by then. A vertex or
index buffer backing or staged-upload allocation (`alloc_capped`) whose
size class the recycle pool cannot serve maintains too, then pops again before
it allocates (`PageBoxPool::acquire_or_retire`): in a burst of allocations,
such as the first frames after device creation, the pool runs empty while
backings native code has finished with wait for the next `Present`, and every
fresh allocation in between raises the high-water mark of `d3d9.dll`'s heap,
whose 16 MiB address-space reservations a 32-bit process never gets back. Only
a miss maintains there, and only while the parked bytes leave room under the
cap for one more box of the class: a pool held at its cap could park nothing of
it, so a miss there allocates without a pass, as before. In a frame whose sizes
repeat, every allocation hits and adds no pass. Maintaining at every allocation
instead would multiply the per-submit passes #891 halved. A disabled pool,
which misses every time, and a class too large to park never maintain on that
path either. The backing of a released buffer takes this route only when the
GPU reads it (a `Direct` buffer). A `Staged` buffer's goes back to its
allocator inside the `Release`, where the next create finds it
(`buffer_backing::frees_backing_at_release`): its draws name the device buffer
and its uploads carry copies of their own, so nothing recorded reads it. One
released while a `Lock` of it is open, packed or not, stays with the device
until the GPU has retired that frame (`DeviceInner::retire_released_buffer`):
only the program can still use it, through its pointer, so it needs no lease,
which a packed one could not have. Metal never sees the backing of a `Staged`
buffer, so it is packed (`buffer_backing::new_backing`): 64-byte aligned, with
64 bytes of slack behind its end, and next to other blocks of a heap instead of
in 16 KiB pages of its own. A length for which that saves nothing, such as
whole pages or any above 64 KiB, keeps its pages. The heap is never the global
allocator, whose other blocks are the driver's own objects: a program that
writes past a packed buffer would damage them. Under Wine it is a Win32 heap
(`platform/win32/packed_heap.rs`) that also leaves 64 unused bytes ahead of
each buffer and frees a block only while the address stored ahead of those is
plausible, made for the first buffer: 64 KiB and its tables at the start, then
regions of 1 MiB that double up to 15.8 MiB. It keeps the freed blocks of the
sizes in use, so little of a burst's memory leaves it once the burst is
released. A second snmalloc by its constants would take about 34 MiB of a
32-bit game's address space before its first block. On a native host it is the
heap of the `Lock` memory source the host named; without a source there is
none, and every buffer keeps its pages. No lease and no pool lane takes a
packed box. A pass drains with a bounded budget, leaving the remainder queued,
then releases the PE owners of finished packets and leases on the API thread
without scanning every live resource, and returns the slots it retired under
one lock. Slots are reused only after every notification has been consumed.
Native code never invokes a PE destructor.

The GPU reads a `Direct` buffer's memory in place, through a no-copy
`MTLBuffer` that takes whole pages, so such a buffer cannot be packed. Small
index buffers share pages instead (`mtld3d_core::shared_pages`): a page from
the heap of the packed backings is cut into slots of one size, a power of two
from 256 bytes to 4 KiB, a buffer takes the smallest slot that leaves it 64
bytes of slack, and a larger buffer keeps pages of its own. One `MTLBuffer`
covers the page, under a `BufferId` of the page's own, so what the encoder
keeps by buffer (the wrapper, its warm-up, its destruction) is kept by page,
and a draw adds the slot's offset to its index offset
(`BufferBacking::binding`).

- A slot given up by a `Release` or a rename waits on the device until the GPU
  has retired the last submission that read it, draws recorded and not sent
  yet included, and only then serves another buffer. Waiting slots count
  towards `memory.vbibRetentionCapMB` by their own length; a page counts there
  only once it is empty and on its way out.
- A page leaves when its last slot is free, except for one empty page of each
  slot size, which stays for the next buffer. With a `Lock` memory source the
  recycle pool parks it and the next new page takes it from there; under Wine
  it goes back to the Win32 heap.
- A slot keeps its page, so a buffer held past the end of its device keeps its
  memory.
- A draw that reads far enough past its buffer would read a neighbour's
  indices. `DrawIndexedPrimitive` knows the range it reads, so a read past the
  buffer's end moves the buffer to pages of its own first, where zeros follow
  what the program wrote into the buffer and its slack. While a
  `Lock` of the buffer is open the buffer stays where the program's pointers
  address it, and that draw reads a copy (`IndexBufferInner::binding_past_end`).
- A program that writes past its buffer reaches the slack and then a
  neighbour. `Unlock` checks the slack; once it was written, one warning per
  device gives the buffer's length, and the device hands out no more slots:
  buffers created from then on have pages of their own, and those that share
  get them at their next rename.

Vertex buffers do not share: which vertices a draw reads depends on its
indices, so a read past the end could not be told apart.

A native **presenter thread** (one per device, owned by `mtld3d.so`, `metal/presenter.rs`) presents what the submit thread committed. A present-bearing frame leaves a packet behind its commit: the layer, the texture to present, its sequence. The presenter takes the packets in order, acquires the drawable, encodes the present route into a command buffer of its own and commits it, so a frame's render work never waits for a drawable and present order is the packet order. The split creates one hazard, a later render overwriting the back buffer before a pending present has read it, and the submit thread resolves it before it commits: a present-bearing submit waits for every pending present to have committed, whether the newest reads the back buffer or a copy, which is the cadence the display already set, costs no copy and keeps the queue one deep except behind a barrier; a submit that must not wait, a no-present mid-frame flush or one a barrier hurried, copies the pending present's frame into a slot and retargets the packet at it; the slot array is as deep as the pipeline (`PRESENT_PIPELINE_DEPTH` in `mtld3d-shared`, which the encoder asserts against its channel and payload caps at compile time), since a barrier hurries every frame the pipeline holds and each copies once, and its textures are allocated only when a copy needs them. So a read-back waits for committed render work and the GPU, never for the display. A backlog a barrier leaves behind the presenter is shown frame by frame at the display's cadence, never skipped or hurried: the pipeline refills on the API thread's side, which keeps the presented cadence even. Barriers (`drain_submit_thread`) set the hurry through `SetPresentWaitPolicy` around their wait for the submits in flight; `Reset`, shutdown and the GPU capture additionally wait for the presenter to go idle and its last present to retire (`WaitForPresentIdle`) before the back buffer or the layer can go. `debug.presentGateFile` parks the presenter before each drawable while the named file exists, the seam the test suite holds a read-back against. A present into a fully covered or hidden window skips the drawable, since nothing of it reaches the screen; `debug.presentOccluded` acquires and presents it anyway. The check reads the flag only on that occluded branch, so a present into a visible window pays nothing for it. A present's minimum duration (vsync, a divided interval, a fullscreen mode's rate the display's rate is a whole multiple of, or `present.maxFps`) goes to `presentDrawable:afterMinimumDuration:`, which counts it from the time the previous drawable was displayed, so in a window that displays nothing (hidden, minimised, fully covered, or behind a locked screen) it has no reference and does not hold. Into such a window the presenter holds each paced present itself until one duration after the previous one into that window, kept on its attachment record as the display keeps a pace per layer (`next_unshown_release`), before it skips or acquires the drawable. A window that reads visible is held the same way once its last 16 paced presents into it while it read visible came back undisplayed (`UNDISPLAYED_PACED_LIMIT`), which each drawable's presented handler reports through a `presentedTime` of 0 and counts on the attachment record; such a present is still handed to the display, and the first one displayed ends the hold. The presenter holds on its kqueue timer (`WakeTimer`, `hold_until`), which a stop and an idle wait wake, so a stop ends the hold and an idle wait (`Reset`, teardown, the GPU capture) releases it at once. The slot counts from the previous release or from when the frame was ready (the submit thread built its packet, before it waited for the previous present), whichever is later: macOS coalesces the timers of a process it runs in the background, so a hold can end a hundred milliseconds late, and the frames ready meanwhile then go at once on the schedule they missed, while a game slower than the pace goes at its own rate with no burst. With the frame-latency bound below, that paces the game as the display would.

A window under `present.clock` is paced by a clock on the unix side instead (`metal/presenter/clock.rs`). The PE side resolves the key against the interval (`clock_rate_for`: the rate for `DEFAULT` and `ONE`, the rate over N for `TWO` to `FOUR`, none for `IMMEDIATE`) and sends that one rate with the layer's pacing, without `present.maxFps` or the mode rate; the attachment record keeps it beside the precise rate of the display under the window (`PresentClock`), which the main thread reads from the display's `CGDisplayMode`. A frame takes the first tick of the window's schedule at or after it was ready, never one at or before the previous frame's, counted from the schedule's start in `f64` seconds so a 59.94 Hz clock does not drift (`next_clock_tick`); a new rate restarts the schedule. The presenter writes the frame's present pass (scale, gamma, HDR; the cursor is a layer of its own) into a slot of the window's ring of textures of the drawable's size and format, kept on its attachment record, commits it, hands the frame to the show thread, holds to the tick on its kqueue timer and then resolves the frame's mark, so the frame-latency wait returns `Present` on the clock. Every clocked frame ends that way, with a pass or without one (occluded window, no layer, no bounds, no refresh for it, no slot or buffer), and counts once towards the window's reconciliation. The presenter never waits for a drawable or a slot there, and makes no `CAMetalLayer` setter call: it measures the drawable size the layer asks for, and the show thread sizes the drawable to the frame's slot before its `nextDrawable`, since `setDrawableSize:` with a new size waits while another thread is inside `nextDrawable` on the layer. With no slot free, the window's oldest frame the show thread has not taken gives way. A slot is held from the claim until the copy out of it is committed, not until the copy completes or the display lets go of the drawable: the next pass into the slot is committed after the copy on the same queue, and the slot texture is an ordinary tracked texture (`newTextureWithDescriptor:`, no heap), so the GPU runs that write after the copy's read, and a texture a resize replaces stays retained by the copy's command buffer. Every device presenting into the window has a ring of its own on the attachment, keyed by its clock state, so every pass into a ring and every copy out of it is committed on that device's queue; a device's rings go when its presenter stops or the window leaves the clock. A copy completes behind the next frame's draws, so a slot held to its copy's completion would cost a frame whenever a crossing's backlog fills the ring. The ring has 3 slots (`macdrv/attachment/clock_ring.rs`): the one the presenter writes, the one the show thread holds while it waits for a drawable, and one for a frame queued behind it. A full ring costs a frame, never the pace: the oldest frame not yet taken gives way or the new one is dropped, and either is held to its tick. That is the only place a frame is dropped for being behind, so the ring bounds the latency a backlog adds: the show thread holds one frame and at most two wait behind it, the newest ones, since an older one gives way at each claim; a deeper ring would let a backlog grow by a refresh per slot. Slot textures are made with no lock held. The show thread (one per presenter, started with its first clocked frame) takes the frames in order. It drops a frame into an occluded window without asking for a drawable, as the direct path skips one, and otherwise shows every frame it takes, however late, after `nextDrawable` on the frame's own layer; it copies the slot onto the drawable with a render pass (drawables are framebuffer-only) and commits at once with `presentDrawable:atTime:` at the tick plus 4 ms, at most one clock period, so the refresh a frame lands on follows from its tick; a commit near the tick makes the display's intervals uneven. The commit frees the slot. A frame the show thread takes late is shown a refresh late, and the frames behind it with it, until a full ring drops one or the clock's drift against the display takes the backlog back. Measured on a 120 Hz panel, a clock below the display's rate shows a frame 4 to 6 ms after its tick and drains a backlog by itself, 1 ms/s at a clock 1000 ppm below. A clock at or above the display's rate (120, 144 or 240 Hz on 120 Hz) has no spare refresh, so after a display hiccup it stays up to about 3.5 refreshes behind its ticks. After a stall of the display the frames the show thread had committed or held are shown stale, then the ring's, which are the newest, at their own latency. A clock faster than the display shows one frame per refresh, tracked on tick times (`takes_refresh`) and decided on the presenter before the frame claims a slot, so a frame the display has no refresh for costs no pass and no slot, and every tick reaches the rule; on the show thread it would see only the frames a full ring left and pair adjacent ticks. An idle wait ends a clocked hold at once, as it ends any hold, and returns only after the frame's mark resolved; it then drops the frames the show thread has not taken and waits until it shows none and every copy it committed has completed. A window that leaves the clock (a `Reset` to `IMMEDIATE`, or the key turned off) does the same for its own frames, frees its ring and waits until the show time of its last clocked frame has passed, before it presents into its drawables directly. One command queue orders the pass before its copy. With `RUST_LOG=mtld3d::unix::present=trace` the presenter logs one `clock:` line per frame at its tick, `released` when its pass committed and the reason (`drop-rate`, `drop-full`, `drop-occluded`, ...) when it did not, with how long before its tick the frame was ready (`ahead_us`), and the show thread one with the frame's outcome there and, when shown, its `nextDrawable` wait (`wait_us`) and its commit lead (`lead_us`).

**The frame-latency bound.** At the end of `Present(k)`, once the frame is admitted, the API thread makes sure frame `k - L` has finished, `L` being the device's maximum frame latency: what an extended device's `SetMaximumFrameLatency` set (1 to 30), 3 until then and on a plain device, and `present.maxFrameLatency` in place of either when it names a number (`mtld3d_core::frame_latency`). So at most `L` presented frames are outstanding, however deep the native pipeline is. A frame is named by the sequence of its present-bearing submission, and it finishes when its draw command buffer has ended (the draw counter, exact as "Retirement counters are exact" says, so its mid-frame flushes are covered) and, when its present waits for the display, once that present was shown or discarded. A present is paced when the attachment carries a minimum present duration (vsync, a divided interval, a fullscreen mode's rate or `present.maxFps`): into a shown window it waits for the display, into a hidden or covered one for the presenter's hold described above, and into a visible window that displays nothing for that hold and then the display. A window under `present.clock` is paced at the clock's period, and its present finishes at its tick, before the display shows it; the draw counter still has to reach the frame. An `IMMEDIATE` present without a frame cap counts GPU completion alone. The submit thread notes every submission on the device's `FrameSignal` (`metal/frame_signal.rs`) before its draw buffer commits, and a paced present gets a mark that its packet carries and that the presenter moves into the drawable's presented handler; dropping the mark resolves it, so a packet the presenter drops and a handler Metal releases without calling both end it. The signal publishes into a PE-owned counter the sequence below which nothing paced is outstanding, so the API thread decides from two atomic loads, and a CPU-bound game, whose frame `k - L` finished long before, never crosses. Otherwise `Present` crosses with `EncoderControl::AwaitFrame`, which the native side serves on the calling thread rather than the encoder's, waiting on the signal's condition variable. Every event that can end the wait wakes it: a draw buffer's completion handler, a submission that failed on the CPU, a paced present resolving, a `Reset`, which releases the paced presents once it has drained presentation, a present the presenter drops because no drawable came, which releases every paced present still owed (the compositor is not handing this layer drawables, so the committed ones may not be shown for as long), a present it drops because the window is covered, which releases the paced presents at or below it (the ones committed while the window was shown) and leaves the ones behind it to their holds, an encoder failure or a rejected frame, which end the signal, and teardown (the presenter's stop and the encoder's destruction), which ends it too and stops every later write into the PE counter. Once the frame's GPU work has finished, the wait for its paced present lasts at most the layer's drawable timeout of one second (`PACED_PRESENT_CAP`), or three of the display's minimum present durations when that is longer (a `present.maxFps` of a few hertz), logged once when it fires; the presents it gave up on are released, so the next `Present` does not wait for them again. The wait holds the API lock, as the `Present` backpressure does; it never runs inside a barrier, and no thread the frame depends on takes the API lock, so it adds no cycle. A parked presenter (`debug.presentGateFile`) keeps a paced frame unfinished, and with it the `Present` that waits for that frame.

Four native compile workers (`mtld3d-compile`, per device, `encoder/compile.rs`) build the shader libraries and render pipelines a draw names for the first time. The encoder keeps the part of a miss that has to be answered at once: the probe of the source-keyed index, the content key, the warm-cache bridge that answers from what prewarm built, and the enqueue, which records the build as pending under its job's ticket in a map of its own, apart from the source-keyed indices, so a draw whose library is built probes exactly what it did before builds went to workers. A worker does the rest: the emission with an emitter of its own, in the language `shader.language` names (from an `Arc` of the parsed program, or its own copy of the fixed-function key), direct native `CompileShaderLibrary` or `CreateRenderPipeline` backend call through `shader_build.rs`, and the cache append through `CacheWriter`, whose sidecar lock serializes it against every other writer. Its result comes back over a channel and the encoder installs it, bookkeeping only, at `begin_frame` and when a draw's probe finds a build in flight, before it decides; an append that failed latches the cache off there. Whether a job appends is decided when it is queued, so jobs queued before a failure still append afterwards, and each failure after the first is absorbed without another warning. Each worker uses the platform default native thread stack and owns its temporary allocations. Startup prewarm and its bounded compilation workers also run on Unix. The PE creation path resolves the cache path once per device, in the directory `shaderCache.dir` names or beside the executable, and passes its native path to the device runtime. Native logs write through the native logger; these workers do not use the PE logging queue.

A library is built once per shader body, the code a key emits, however many shader keys emit it. Every entry point is `mtld3d_vs` or `mtld3d_ps`, so keys whose shaders do the same work emit the same code: a key can hash state the code does not read, and two programs can differ only in tokens the parser skips, such as comments. A worker hashes the code it emitted (`BodyId`, the 128-bit xxh3 and the language, so an MSL body and an AIR body never share an id) and claims the body in the encoder's `BodyTable` (`mtld3d_core::async_compile::bodies`), which the encoder shares with its workers through an `Arc`. A body built before answers with its handles and the key routes to them without a compile; a body another thread is building makes the claim wait for that build, which waits for no other thread, so the wait ends; only a new body compiles. The table is touched only on a library miss, never on the draw path. A body is its id and its byte length, without a compare of the code: a second body of another length under one id builds apart, owned by the table all the same, and logs once. The table owns every library and function it holds. `lib_cache`, the source-keyed indices and the pre-warm's per-record list are routes to those handles that own nothing; teardown destroys from the table alone, after the workers joined, and the reset cleanup forgets the table's failed bodies with the indices' failed keys. Every key that reaches handles, built or shared, appends its own record to the cache file, after the body is published to waiting claims. Pipeline keys hold the function handles, so keys of one body build one pipeline, and a key that shares a body appends no pipeline recipe of its own when its pipeline key matches one already built. The pre-warm emits every record in the same language, hashes the code, compiles each body once into a table of its own, routes every record to its body, and hands the table to the encoder, which absorbs it at ingest; a body whose pre-warm build failed is not taken over, so a live miss tries it again.

With `shader.language = air` a library loads from a metallib through `newLibraryWithData:` instead of compiling from text. AIR can be refused in three places, and each has an MSL form behind it (`mtld3d_core::shader_emit::fallback`, used by the workers and by the pre-warm through `shader_build.rs`):

| Refused by | What is built instead | What changes for other draws |
| --- | --- | --- |
| The emitter | The MSL library of the shader | The shader key routes to it, so every pipeline of the shader uses it |
| Metal, loading the library | The same | The same |
| Metal, building the pipeline | That pipeline with the MSL pixel function and, if that is refused too, with both MSL functions | Nothing: both shader keys keep their AIR libraries |

A pipeline built this way is cached under the key of the AIR functions the draw names, so no stage of another language enters a key, and the MSL libraries belong to the body table. The pixel function goes first because the AIR vertex function then keeps computing the position every other pass of that shader computes. A pass that tests for equal depth against another language's vertex function depends on both computing the same bits; `a_vertex_shader_computes_one_position_in_both_languages` checks that. Nothing about a refusal is stored on disk, so the next launch tries AIR again. The log names shader and reason once, a pipeline refused in both languages with the reason of each, and the counts are in the compile summary line and in the PERF rows.

Before a draw's resolve reaches a cache, the encoder answers it from three memos
of the draws before it. `StageLibraries` (`encoder/compile/libraries.rs`) keeps
one entry per stage keyed on the address of the stage's source record (and, for
the pixel stage, the draw's variant), since a snapshot re-sends a stage's record
only when the application changed it. A programmable stage's key keeps only the
state its program reads (`mtld3d_core::dxso::ProgramReads`, computed once per
program): the pixel variant drops the sampler kinds of undeclared slots, the
projection flags of stages no instruction projects, the colour outputs and
depth export the shader does not write and flat shading when it reads no
colour, and the vertex key drops the kinds of undeclared vertex fetch slots, so
draws that differ only there share a library. A fixed-function pixel variant
keeps the sampler kinds of the stages its cascade samples alone
(`ProgramReads::fixed_function`), and a fixed-function vertex key drops its
point scale on a draw that rasterizes no points. Every pixel variant keys any
vertex fog formula as one and an alpha test that discards nothing as no test.
The API thread sends the fixed-function keys before the canonical pass; the
encoder replaces each with its canonical form (`FfVsKey::canonical`,
`FfPsKey::canonical`), so two states whose functions emit the same text share
one key, library, disk record and pipeline. `CanonicalSources` in
`unix/unix/src/encoder/compile/libraries.rs` keeps the last record per stage:
a draw naming that record reads the copy, and a new record runs the pass only
when its raw key differs from the last one, so two alternating keys run it at
every switch. The count is bounded by the records the API thread sends, not by
the draws. A record address names one
immutable record only while its packet replays, so `begin_frame` forgets the
entry before each packet, as does every write to a library index. The
depth-stencil resolve keeps the previous draw's `DepthStencilSnapshot` and
state. `PipelineMemo` (`windows/core/src/pipeline_memo.rs`) keeps the last 24
built pipeline snapshots with their handles, with least-recently-used
replacement, so a draw whose snapshot equals one of them skips building the
`PipelineKey` and probing the pipeline cache. 24 entries do not hold every
pipeline of a busy frame, only the ones its draws alternate among: the
`wow112` benchmark builds 88 pipeline states and the memo answers 98.6 % of
its draws, against 97.8 % in the World of Warcraft 1.12 window that scene is
calibrated on. The memos hold built states only, so a pending or failed key
goes to its cache on every draw, and the pipeline memo is never invalidated
because the pipeline cache it fronts never evicts. Builds with debug
assertions check each library and depth-stencil answer against its cache.
`pipeline_memo_hits_total` and `pipeline_memo_calls_total` in the `perf-kv`
line count the pipeline memo.

A draw whose library or pipeline is pending is left out of its frame only when leaving it out loses nothing for good, which `mtld3d_core::async_compile::may_skip_draw` decides from what the draw depends on: a whole `Clear` has to have reached every colour target the pass attaches in this presented frame and the one before; and the depth and stencil planes the draw tests or writes have to have been cleared in both frames too, each plane on its own. The encoder's clear paths record into a `ClearHistory`, which keeps per texture, subresource and plane the last two frames that cleared it and forgets an attachment once a frame goes by without its clear. Texture handles are addresses Metal hands out again, so a texture is forgotten when it is retired, and a `Reset` forgets them all. One clear is not enough: a target cleared and drawn once (a baked shadow map, an impostor, a UI cache, a thumbnail read back later) is cleared exactly when its shaders are cold, and a skip would lose it for good. A draw into the back buffer is judged by the clears like a draw into any other target, under every swap effect: a frame that does not clear it starts on an earlier frame, so a picture drawn into it once stays until something is drawn over it. That holds for a multisampled back buffer too, since its samples are dropped only by a presenting submission that draws into it, which is not known when a draw is judged. A game that does not clear the whole colour of the back buffer every frame therefore waits for the builds of its draws into it: a clear of depth or stencil alone, or one through a smaller viewport or rectangles, does not count, and neither does a clear in a frame that another swap chain's `Present` ends when the next frame makes none. Every game waits on the first turn of each back buffer after `CreateDevice` or `Reset`, since two clears are needed. A swap chain that flips draws into each of its buffers once per turn of the ring, every second frame with one back buffer and every 31st with 30, so the history records which texture each frame's header names as its back buffer, in 32 turn slots (`BACK_BUFFER_TURN_SLOTS`, one more than the longest ring), and for that texture "the frame before" is the last frame it was the back buffer (`ClearHistory::previous_turn`); for every other texture it stays the previous frame. A rebuilt target also has to be read only by work that is rebuilt: the history marks a texture as feeding kept content, for the next 600 presented frames (`FEED_MEMORY_FRAMES`, so a periodic kept read keeps its mark between reads), when it is the source of a `StretchRect` into a destination that is not itself rebuilt (a `StretchRect` over a whole colour target counts toward that target's streak as a clear does), or when a pass whose own targets are not rebuilt samples it; such a texture counts as kept. For these reads, unlike for a draw into it, the back buffer under the discard swap effect always counts as rebuilt (`PassState::is_discarded_back_buffer`; not in a frame another chain's `Present` began): a game that covers it with its scene target every frame and never clears it keeps the skip for its scene draws. The gap is a picture first drawn into a target that is cleared every frame and then put on an uncleared discarded back buffer once, which can stay missing until it is drawn again. Under `FLIP` and `COPY` the read marks the target. A second gap holds for every target and swap effect, because two clears in a row are evidence and not proof: a picture drawn with a new shader in the last of several cleared frames stays missing when the frames after it draw over a part of the target without a `Clear`. Which pass samples which texture is recorded by the pass state as one push per texture bind (the bind dedup keeps that to one per texture change), indexed from the first application pass so an upload pass spliced in ahead does not shift it, and judged once per submission (`mark_kept_reads`) before any pass rule removes or merges a pass: a pass whose colour targets, depth plane, or a stencil plane it writes are kept marks each texture it read that has a recent clear, and marking repeats until nothing new is marked, so a chain of scratch targets that sample each other into a kept one is marked in the submission that reads it. A `StretchRect` link is judged when the copy runs, against the marks made by then, and a link across a mid-frame flush is judged in the later submission, so each such link in a chain can leave one more frame unprotected. `UpdateSurface` and `UpdateTexture` need no mark: their source is system memory, which no draw writes. A read-back to system memory (`GetRenderTargetData`, `GetFrontBufferData`, a back-buffer `LockRect`) marks nothing either: a mark protects only later frames, a one-off read-back (a screenshot) sees its own frame's skipped draws whether or not it marks, and a read-back repeated every frame (a probe or picking buffer) takes a fresh copy each time, so marking would only cost such a target its skipping. None of this is on the path of a draw whose builds are done: the skip test runs only on a pending resolve, and the miss and slow paths of the library and pipeline resolves are out of line. The residual is the first frame of a kept read: marks are made at the end of the submission that reads, so a draw left out of the back buffer or a scratch target in that frame, or in the frames before a periodic read first happens, is missing from the kept copy that frame makes. No draw is left out while an occlusion query is counting, since the application reads that count back; a depth prepass left out before the query began can still make that one frame's count high, never low. Any draw that fails the test is kept, and its builds are waited for at the end of the submission rather than at the draw. The draw is encoded with a placeholder in its `SetRenderPipelineState`: the top bit of the handle, which no user-space address has, over a per-submission `DeferredPipelineId` naming a record (`mtld3d_core::async_compile::DeferredPipelines`) of what is still building, and its jobs move to the urgent lane at once. A library that lands, at a draw's drain or later, queues the pipeline it completes. `finalize_submit`, the one producer of every submission's payload, then waits for exactly the tickets its records still name, installing each build as it lands, so the stall is the slowest library plus the slowest pipeline instead of their sum over the draws, and rewrites every placeholder to its real handle before the debug replay of the draw states and before any pass rule reads the commands (Rule H looks up a no-colour sibling by the real handle, Rules H and J move command indices). A placeholder whose library or pipeline failed is removed together with the draws bound under it, up to the next pipeline bind; the binds they emitted stay, since later draws rely on them through the dedup. The records are cleared with the sweep, so none crosses a submission. A draw that leaves a 1x1 render target 0 out (`rt0_drop`) still waits at the draw, because its failed no-colour pipeline retries with render target 0 attached, which has to be decided before its pass opens. A draw through a `NULL` render target 0 takes the placeholder like any other: it has no colour attachment to retry with, so a failed pipeline drops it, and its pass attaches no colour target for the skip test to judge, only the depth and stencil planes. Workers take the queue's urgent lane first, then the pipelines whose libraries are built, then every other job, each lane in the order it was queued: a pipeline is queued only once both its functions exist, builds in a few milliseconds, and every draw that needs it is otherwise ready, while a library takes tens of milliseconds and its draw waits for a pipeline after it anyway, so a burst of new shaders cannot hold back the pipeline of a draw whose libraries have landed (the no-colour sibling, which nothing waits for, keeps the normal lane). A wait moves its jobs to the urgent lane of the queue, takes back any a worker has not started and builds it on the encoder thread, and blocks on the result channel only for a job a worker is already running. The submission's wait leaves the oldest urgent jobs, as many as there are idle workers, to those workers rather than taking them back, so the pipelines of several landed libraries build side by side instead of one after another on the encoder; a draw's own wait takes its jobs back first, as it always did. `shader.asyncCompile = false` makes every pending draw keep its frame this way; the same queue and workers serve both modes. The no-colour sibling of a pipeline builds asynchronously and nothing waits for it: until its mapping lands, Rule H keeps the pass's colour. `Reset` builds whatever is still queued, inline on the encoder thread, before it forgets the failures, and teardown drops the jobs no worker started and waits for the running ones, so every handle a worker made reaches the caches that destroy it. The workers are spawned from the encoder thread's startup, never from `DllMain`. Teardown closes their queue and joins every worker before releasing device resources.

EVENT query polls queue an open frame through the same asynchronous path with
Present suppressed, then observe `coherent_seq` for GPU completion. Queue admission
retains the existing bounded backpressure; the poll does not wait for encoding or
submission to finish. A later poll of the same issue queues no additional frame.
An END issued before anything is recorded since the last frame swap fences the
frame that swap handed over (`query_fence::event_end_seq`), so its polls queue
nothing.

`Present` must not process the window's messages: a game may release the
presenting device in a message handler. The capture chord is therefore read with
`GetKeyState`. `GetAsyncKeyState` processes the Mac driver's pending events under
Wine, and a resize macOS made then arrives as `WM_SIZE` inside `Present`. The
cursor query is not free of this: once the pointer has rested for 100 ms,
`GetCursorInfo` waits for the driver's main thread, which may send
`WM_ENTERSIZEMOVE`, `WM_SIZING` or a min/max query meanwhile if the user starts to
resize the window. No other call answers the cursor's display count, so `Present`
runs its cursor calls as a window step (see Application multithreading below), and
so does `SetCursorPosition`, which reads and moves the pointer. A device released to
zero in one ends once the calls are through, and `Present` returns
`D3DERR_INVALIDCALL`, as a `Reset` does whose device ended in it.

Both device and swap-chain `Present` build their continuation frame after the
chord poll and the cursor calls return. A `WM_SIZE` during one of them would
drain the encoder and replace the implicit textures, and a frame built before
it would restore the retired handles after the resize reseeded
`current_frame`. If the device then requires `Reset`, `Present` returns
`D3DERR_DEVICENOTRESET` before creating or submitting another frame.

A **PE log thread** (one per process) forwards d3d9.dll's formatted log lines. Its `env_logger` sink copies each line into an unbounded channel, so the PE caller pays formatting, a line allocation and a queue push; the log thread drains the queue through the `WriteLog` thunk into the process's log file. Native callers, including the encoder and its workers, use the Unix `env_logger` and `FileSink` directly on the calling thread. That path takes the shared file-sink mutex and writes the file, appends to the startup backlog, or falls back to stderr; these costs remain on the native caller, without the PE logging queue or `WriteLog` thunk. The PE log thread starts from the first `Direct3DCreate9`, never from `DllMain` (loader lock), after the resolved `mtld3d.conf` has named the file's location through the `OpenLog` thunk; lines logged before that wait in the queue on the PE side and in the file sink's backlog on the unix side, so the file starts with the identity lines. A fault report cannot rely on that thread: the PE side's exception handler and panic hook send the report themselves, marked by how bad the fault is, and the report of a crash, a fault that ends the process, has the unix side open the default location (below) rather than keep it in the backlog. The panic hook forwards the queued lines first. The exception handler cannot: it runs on whatever thread faulted, which may be one Wine started without thread-attach notifications or one past its thread detach, where `TEB.ThreadLocalStoragePointer` is null, so nothing it reaches reads a Rust thread-local (the queue's channel does) or allocates, and its report is one `WriteLog` thunk from a stack buffer. It lives as long as an `IDirect3D9` does: it holds a reference on `d3d9.dll` for its lifetime and exits through `FreeLibraryAndExitThread`, so a `FreeLibrary` cannot unmap the image under it, and the last interface's `Release` sends it the stop and waits for it to be gone, so a `FreeLibrary` that follows (the probe pattern of launchers: load, `Direct3DCreate9`, release, free) finds no thread of ours in the image. `DllMain` can do neither: its `DLL_PROCESS_DETACH` runs under the loader lock, which a thread exit needs too. For the same reason a last `Release` whose caller holds the loader lock (another DLL's `DLL_PROCESS_DETACH` during a `FreeLibrary`, a TLS callback) sends the stop and returns without waiting: the thread's own reference keeps the image mapped until it is gone, and an interface created before it has put the queue back starts no thread and leaves its lines queued for the next one. Lines logged while no thread runs wait in the queue for the next interface. Once a `CreateDevice` has been called, the image is pinned for the rest of the process, so that `FreeLibrary` leaves it mapped and only the process exit reaches its `DLL_PROCESS_DETACH`.

A **PE address-space watch thread** (`mtld3d-mem-watch`, one per device, 32-bit builds only, `device/mem_watch.rs`) walks the address space and logs what it finds, as "The address-space watch" below describes, so the API thread never pays for the walk. The hand-off is `mtld3d_core::watch_handoff`, and nothing on the API side of it waits: every 600 presents `Present` offers the sample's index into a one-deep queue (a sample offered while one is still queued is skipped), and at every present it loads one atomic slot where the thread leaves the index of the sample whose figures it wants. When one is there, the present takes it, computes the device's own figures and sends them back, with that index, into a queue that never refuses. The figures stay on the API thread because the live textures' staging changes there without a lock and the upload leases sit behind the encoder's retirement lock. The thread runs on a 256 KiB stack, since a default 2 MiB one would be reserved in the space it watches. It starts with the device, after `DllMain` and with the image already pinned, and never takes the API lock. The device's release drops the API side of the hand-off first, which wakes the thread wherever it waits, and then polls for its end (`mtld3d_core::thread_wait`). The wait is bounded by the sample the thread is on, its walk and, on a crossing, the region map's second walk and sort, plus one walk for a sample still queued. A release whose caller holds the loader lock does not wait: in a process exit, Wine has terminated the other threads before any `DLL_PROCESS_DETACH` runs, so a release from another DLL's detach or a static destructor would poll a dead thread forever. It lets the thread go, which is safe because the thread borrows nothing from the device and the image stays mapped. A device whose thread did not start logs that once and keeps only the breakdown, logged from `Present`, with no walk and no thresholds; a 64-bit build starts no thread.

**AppKit stays on the main thread.** Every `AppKit` object the unix side touches (the metal view, its window, the screen under it, `NSApp`, the notification center) is created, read and released on the main thread, whatever thread the thunk arrived on. The two dispatchers in `metal/macdrv.rs`, `run_on_main_thread_sync` and `run_on_main_thread_async`, and the registry helpers `retain_view` / `retain_layer` are the only doors. The synchronous one goes through Wine's own `OnMainThread` (the `on_main_thread` entry of the `macdrv_functions` table) where Wine publishes it: winemac's main thread, while it waits for a Wine thread to answer a query, runs Wine's request source but never the main queue, and a thread waiting in `OnMainThread` answers the queries addressed to it, so a hop from the API thread during `CreateDevice`, `Reset` or `Release` does not stall a resize or pasteboard query until it times out. Without the table, or when the entry returns without running the work (CrossOver's arm64 build publishes it as a stub), it falls back to `dispatch_sync` on the main queue; the block claims its run on a state it shares with the caller, so a stub that kept the block and ran it later would find the run taken. A thunk latches what it knows on the device's attachment record and dispatches the walk, and the dispatched closure runs in an autorelease pool of its own so what it autoreleases drains at the layer's frame rather than in winemac's request-loop pool. The marker inside is always the checked one, so an off-main walk aborts at a named site instead of corrupting `AppKit`'s per-thread state. `docs/CONVENTIONS.md` §"AppKit work runs on the main thread" is the rule; `make audit` bans the unchecked marker.

**Application multithreading.** A device created with `D3DCREATE_MULTITHREADED` may be called from any application thread, and so may every object it created. Every `IDirect3DDevice9` entry point, and every entry point of every child object, holds the device's `ApiLock` (`windows/core/src/api_lock.rs`) for its duration: a reentrant lock, an owner thread plus a depth, so `Reset` applying state through the setters an application calls, or a child `Release` reaching the device's own release, re-enter freely, and the outermost return releases. A thread that finds the lock taken tries for it at every release until none has woken it for 1 ms (`CLAIM_AFTER`), the releases it lost to another thread span that long, or it has lost 100 of them (`LOST_WAKES`), and which of the threads that try gets it is open; the one that just left usually does, so two threads that share a device do not switch at every call. After that it claims the next turn: a thread that finds the lock free but claimed waits up to 1 ms before it takes it, so the one that just left does not come first again. A waiter therefore gets its turn about one hold after its claim, also next to a thread that enters again at once; which of several waiters that claim comes first is open. Every wait of 1 ms here can end late: it takes about 1.5 ms, and tens of milliseconds in a process the system runs in the background, where the releases of the other thread end one sleep after the other before it times out. So the waiter also looks at the clock, but only at every 10th release it lost (`WAKES_PER_LOOK`), since a look lengthens the time it holds the mutex inside the lock that every call takes; next to holds of 1 ms or more it claims after 20 lost releases at the latest. A claim lasts for one turn and the waiter renews it, so a thread the application terminates while it waits costs the next one 1 ms once. The guard is the first statement of the thunk, ahead of its `ApiTimer`, so a wait for the lock counts as API time, and `make audit` checks that placement. The lock is the outermost lock in the PE side: `live_textures`, the departed-texture list and the cursor module's `DEVICE_INSTANCES` are leaf mutexes taken under it. `DEVICE_INSTANCES` stays a leaf although the subclass install and removal hold it across `IsWindow`, the `GetWindowLong(Ptr)` read-back and `SetWindowLongPtr(GWLP_WNDPROC)`: checking a window, reading or replacing its procedure sends the window no message, so nothing runs that could take another lock. The same holds for the cursor window procedure's end of a counted call, which clears one device's resize hide suppression under it and logs only once it is released. It is held across `Present`, so a second thread waits up to one frame behind the presenter, as it does on native. The encoder, submit, prewarm, compile, log and address-space watch threads never take it: none of them calls back into the device, so a thread that holds it while waiting on them cannot form a cycle. The lock lives outside `DeviceInner` (leaked at creation) because a child `Release` can free the inner while the guard its thunk took is still live, and because a texture keeps using it after its device is gone. A texture carries the pointer to the lock that covers it, and its surfaces and volume levels go through their container for it: a texture holds a reference on its device, but an application that releases the device until its count reaches zero gives that one back too, so a call on the texture can arrive while that final `Release` tears the device down. The texture keeps the lock of the device it belongs to across the detach that teardown does, so such a call waits for the teardown to end and then runs on the texture alone. Every other object keeps its pointer to the device instead, so the device counts those the application holds (`device_wrapper_follow`): one that ends while the count is not zero destroys its Metal objects, drops its watch thread, its upload snapshots and its frame storage, and stays allocated, with its encoder failure latched so that no call of those objects reaches the encoder, until the application releases the last of them. The count and the end share one atomic word (`windows/core/src/device_followers.rs`), so that either the end or the last release frees the device, also without the lock. A bind that moves a texture to another device moves it to that device's lock, since that device's threads are the ones working on it from then on; a call re-reads the pointer after it entered the lock and moves along if it changed, and the move itself is serialised only against the adopting device, which a texture two live devices use at once, outside what D3D9 allows, is the one way to race. A `Release` that overlaps the move of a managed texture leaves a reference on the adopting device, which then never ends, and can end the device the texture leaves early. The device the texture leaves still caches its storage, and the move does not take that device's lock either: it leaves the id on that device's departed-texture list, and that device records the destroy into its own frame at its next hand-off, under its own lock; taking its lock in the move would let two devices trading textures in opposite directions deadlock. The device reference a texture brings along follows the same rule: a device counts its references, and those `D3DPOOL_MANAGED` textures hold among them, in one atomic word (`windows/core/src/device_refs.rs`), so the move gives a managed texture's reference back without the other lock while other references are left. The last one ends the device, which takes that device's lock, so the move leaves it, and the reference of a texture in any other pool, to `ApiLock::after_leave`: the thread runs that release once it has left the adopting device's lock. The D3D8 frontend holds references of its own, so its device does not end that way: once the application has released it, the device tells the frontend of every reference a child gives back, by its last release or by a move, and the frontend ends the device when only its own are left. It is told inside that device's lock, from the count to the end, since another thread could end the device in between. A device only managed textures hold hands off no frame by itself, since its application released it. It submits one at the `Release` that leaves it so and for every 16 of its textures released after that, and an adopting device has it submit one, again through `after_leave`, when it hands off its own next frame, so the storage of textures that left it does not stay until the last of them goes. A device created without the flag has no lock and pays a null test and two loads per entry point: the lock's pointer, and the device's count, which names a call on a device that has ended in the log. The cursor window procedure does not take the lock: it runs on the window thread, and a `Reset` or fullscreen transition holding the lock sends that thread synchronous messages, so a window thread waiting for the lock would deadlock the thunk. Native D3D9 has the same hole and applications keep the window thread out of D3D calls during `Reset`. A `Reset` that stays fullscreen sends none when the display mode was left alone and the window is in place already (`fullscreen_rect_in_place`); one that changes either still does. A thread that has waited two seconds for one hold of the lock warns once, naming its own thread, the holder's and the entry point the holder is in, which for a D3D8 call is the function of `d3d9.dll` it enters through. What the procedure runs unlocked is the cursor latches on `WM_SETCURSOR` and `WM_ACTIVATE*`, the resize hide suppression a `WM_SIZE` arms on a shown cursor until the outermost call of the procedure on that window returns (each window's `DEVICE_INSTANCES` entry counts those calls), the client surface request it sets for every device on the window on a `WM_WINDOWPOSCHANGED` that can move the client area (an atomic OR into each device's `DisplaySinks`, made under the `DEVICE_INSTANCES` lock), the fullscreen window lookup, the auto-resize on `WM_SIZE`, the restore of a fullscreen window on a `WM_SYSCOMMAND` with `SC_RESTORE`, which calls `DefWindowProc` synchronously before the game's procedure gets the command and reads the device no more after it, the registry mode restore on a `WM_ACTIVATEAPP` that deactivates a fullscreen device, and the two fullscreen repairs it posts to itself and runs when the window thread dispatches them: `WM_APP_REASSERT_FULLSCREEN`, after a `WM_SIZE` that left a fullscreen window short of its monitor, re-covers the monitor, and `WM_APP_REACTIVATE_FULLSCREEN`, after a `WM_ACTIVATEAPP` that brought the application back, sets the device's display mode again and re-covers the monitor. The device those paths work on is the pointer the window's `DEVICE_INSTANCES` entry holds, read under that map's mutex and used after the mutex is released: the first device on the window, except that one only managed textures still hold goes behind the others. A device's final `Release` removes it from its window's entry, and the last device on the window puts the original window procedure back while the hook is still the window's procedure (otherwise the entry stays with no device and the hook only forwards; on a window that no longer exists the entry goes without a restore), before it frees anything, so a message dispatched after that never reaches the device, but a message already past the lookup finishes against a device another thread is releasing. The window's `WM_NCDESTROY`, once the hook has forwarded it, drops the window's entry whether devices are still registered on it or not: no message reaches the window after it, and a later window given the same handle value has to install the hook rather than join a stale entry; a device still registered then leaves a window the map no longer knows. So a user resize or an activation change on the window thread while another thread draws, resets or releases the device under the flag is the documented residual. Native D3D9 leaves the same window open: its window hook looks the device up under a lock of its own, drops that lock before it handles the message, and runs its focus and activation handling outside the device lock, and on Windows an application that changes focus while a `Reset` runs, or calls `Reset` from a focus-change message, crashes with an invalid memory access. The two repairs, a `Reset`'s window transition and the one a device only managed textures hold makes when it leaves fullscreen send window messages, the cursor calls of `Present` and `SetCursorPosition` can have Wine run the window's procedure, and a handler may release the device to zero in one. Each runs as a window step (`Direct3DDevice9::run_window_step`): the final `Release` then returns 0 and leaves the teardown to the last step the device is in, which takes the device's lock for it, and a `Reset` or `Present` that ended its device that way answers `D3DERR_INVALIDCALL`. The `Present` of an additional swap chain is such a step as a whole and pins the swap chain, which a handler may release to zero as well, so the texture it shows retires behind the frame. A handler that leaves the device to its managed textures has the last step give the display mode and the window back in the same way, after the change the step was making and not in the middle of it. The steps are counted in the wrapper, in one atomic word with the release (`windows/core/src/window_steps.rs`), since they nest and the repairs run without the lock.

**D3D8 on the same lock.** The D3D8 frontend, `d3d8.dll` or the native `Direct3DCreate8`, has no lock of its own. Every D3D8 entry point enters the lock of its D3D9 object first, through that object's `IMtld3dPrivate` (`windows/d3d8/src/api_lock.rs`), and leaves it on return, so a D3D8 call that makes several D3D9 calls (`SetIndices`' base vertex added to each indexed draw, a vertex-shader handle set as a declaration, a program and constants) runs as one unit for every other thread, and the D3D8 device's own state needs no synchronisation. The lock is entered and left in `d3d9.dll`, handed across as an opaque token, so its layout stays in one image. A D3D8 child enters through its own D3D9 object, never through its device, for the reason a D3D9 texture carries its lock. Every device queries the interface once, when it is made, since it also answers why a `Reset` was refused; a child queries it once, when it is wrapped, and only on a multithreaded device. Any other device's D3D8 entry points pay a flag test and take no lock.

```
API thread (PE)            Encoder (Unix)          Submit (Unix)         Presenter (Unix)
───────────────            ──────────────          ─────────────         ────────────────
D3D call → record bytes
Present → enqueue ───────→ decode and replay
        → next frame       translate D3D9 → Metal
                           finalize payload ────→ replay and commit
                                                 queue present ────→ drawable and present
```

## Thunk vs Command

The ordinary frame boundary carries typed D3D9 operations through
`SubmitEncoderFrame`, not individual Metal calls. The native encoder builds
`Command` records for Metal replay, and resource creation, uploads and
compilation call native handlers without another PE crossing.

Lifecycle, shader registration, synchronous controls and readbacks have
explicit thunks. `SetCursorOverlay` retains its coalesced main-queue update;
`SetPresentWaitPolicy` can wake presentation before an API-side synchronous
flush waits behind the encoder. These controls do not justify per-draw
crossings or moving native translation back onto the API thread.

Thunks describe the work crossing the runtime boundary, including batched D3D9 work and lifecycle or synchronization controls. Name them after that work rather than mechanically mirroring COM methods. Internal native calls do not need a thunk. Keep COM identities and application-visible reference counting on the PE side; D3D9 translation and native resource ownership may live on Unix.

## A readback into system memory rides the frame

D3D9 owes the pixels of a `GetRenderTargetData` or a `GetFrontBufferData` when
the destination is next read, not when the call returns. A copy into a
`D3DPOOL_SYSTEMMEM` or `D3DPOOL_SCRATCH` offscreen surface, or into a level or
cube face of a texture in either pool, is therefore recorded in the frame
packet (`ReadColorToMemoryOp`) instead of flushing the frame and waiting for
the GPU. The encoder resolves the source (a standalone colour handle, the
front-buffer or back-buffer texture for the front buffer, or the texture a
render-target level belongs to),
wraps the destination's memory (the surface's own, or the texture level's
staging) in a `Shared` buffer that retires with the submission, and queues a
`ReadColorToBuffer` blit in the ordered blit stream after the current pass, so
the copy reads every draw recorded before the call and none after. The op
leases the memory to the encoder (`GuestPageLease::for_owner_pooled`), which
ends the lease once that buffer is destroyed: the application may release the
destination as soon as the copy is done, before any drain. The
submission encodes it on the frame's command buffer, resolving a source
rasterized smaller under `render.scale` up to its logical size first, as a
back-buffer `LockRect` does. An implicit swap chain that flips keeps a
front buffer (see "The implicit swap chain flips" below), which holds
the presented image until the next `Present`, and the front buffer is read
from it. A chain that copies has none, so the back-buffer texture is read
there: a call after `Present` and before the next frame first writes the back
buffer returns the presented image, a later one the frame being drawn (a kept
divergence, `docs/STATUS.md`).

### The implicit swap chain flips

`mtld3d_core::present::swap_chain_rotates` decides it from the present
parameters: `D3DSWAPEFFECT_COPY` and a windowed `D3DSWAPEFFECT_DISCARD` chain
with one back buffer copy, every other chain flips.
`present::swap_chain_buffers` gives the number of buffers: one for a chain that
copies, `BackBufferCount + 1` for one that flips (a back buffer per index and a
front buffer). The PE side calls `CreateBackbuffer` once per buffer, at
`CreateDevice`, `Reset` (which also recreates when the count changes) and an
automatic resize; each call makes a colour texture, its sRGB twin and, on a
multisampled chain, a multisampled companion with its twin. The device keeps
them in a `BackBufferRing`: index `i` is `GetBackBuffer(i)`, the last entry the
front buffer. A `Present` of the implicit back buffer
(`DeviceInner::flip_implicit_swap_chain`) rotates the ring after the outgoing
frame recorded its last command: back buffer 0 becomes the front buffer, every
other back buffer moves down one index, and the front buffer becomes the last
index. The rotation moves four handles per buffer in a `VecDeque` and
allocates nothing. The outgoing frame's header still names the texture it
presents, and the next frame's header names the new back buffer 0, so nothing
else crosses the boundary.

A frame's first pass on the back buffer loads it unless a `Clear` of the whole
target comes first, under `D3DSWAPEFFECT_DISCARD` too. D3D9 calls the contents
undefined there, but drivers leave an earlier frame in the buffer, and a game
that draws only a progress bar without clearing shows it around the bar. That
frame is the one just presented on a chain that copies, and the one presented
as many `Present`s ago as the ring has buffers on a chain that flips.
`CreateBackbuffer` clears every texture it makes to opaque black, so the first
frame after `CreateDevice`, a `Reset` that recreates the chain or an automatic
resize loads black. A `Reset` that changes neither the size, the sample count
nor the number of buffers keeps the textures and what they hold. The exception
is a multisampled back buffer: a submission that draws into it and presents it
resolves it and drops its samples, so there is no earlier frame to load, and
the next first pass without a `Clear` opens on opaque black
(`PassState::dropped_samples`, a kept divergence, `docs/STATUS.md`).

Each back-buffer surface carries its index and resolves its handles from the
ring on each call, so it follows the rotation. A render-target binding holds
handles, so the index is resolved where a binding is made: `SetRenderTarget`
binds back buffer 0 as the frame's back buffer and any other index as a
standalone colour target, and a `Present` that rotates, and an automatic
resize, point each saved binding of a back-buffer index at that index's new
textures (`retarget_implicit_bindings`, one check per render-target slot). No
draw does any of this. Another swap chain's `Present` rotates nothing. The
presenter's wait for the pending present before a later submission commits
stays as it is. On a chain that flips the next frame no longer writes the
texture a pending present reads, but a chain that copies keeps one texture
that the next frame writes, a frame can still write an additional chain's
texture, and the wait does not know which textures a submission writes.

The destination keeps the seq of the frame that carries the copy
(`QueuedReadback`; a texture keeps one per subresource) and settles the way an
EVENT query polls (`QueuedReadback::settle`) before its memory is locked,
handed to `GetDC`, used as an `UpdateSurface` or `UpdateTexture` source, read
back into again, moved or freed: one atomic load once `coherent_seq` has
reached that seq. A texture level also settles before the texture's final
release parks its staging in the page-box pool, before the texture moves to
another device, and at a bind for sampling. A bound texture uploads its levels
from a draw's stage walk, which cannot submit the frame a copy rides, so a
texture holds no queued copy while it is bound: `SetTexture`, a vertex texture
bind and a state block's apply settle it, and a copy into a level of a texture
that is already bound settles before the call returns. While the GPU
has not finished it, the settle hurries presentation, submits the open frame
if the copy is still in it, sends a `CommitSubmitted` request, and then waits
on the API thread on the device's frame signal (`AwaitDraw`, the GPU half of
the frame-latency wait, which a draw buffer retiring wakes). Under
display-synced presents the encoder can be blocked on a submit that waits for
the previous present to commit, so the hurry goes out before the submit and
the request, as it does for `retire_uploads_through`; the request queues
behind the frames already sent, drains the encoder's submit thread and puts
the present-wait policy back however it ends, and it is sent whenever the
hurry was, even when the copy finished meanwhile. The wait is for the copy's
own frame alone, which is the whole frame since retirement is counted per
frame; `retire_uploads_through`, which a device without the signal falls back
to, also waits for the uploads and for the first command buffer still pending
at or after that frame, which in an unthrottled loop can be a later one. A
game whose frame outlasts the GPU's turnaround, or that reads a copy two frames
after it was made, finds it done and never waits. The readbacks that return a
pointer (a `LockRect` or `GetDC` of the back buffer, of a lockable render
target, or of a level the GPU wrote) stay synchronous.

The settle borrows the destination's own device, so it runs only under that
device's lock and with no borrow of it live. The surface's and the texture's
own `LockRect`, `GetDC` and `Release` hold that lock because each takes the
lock of the device that owns the object. The device and swap chain entry
points hold only their own device's lock, so `GetFrontBufferData` (the
device's and the swap chain's) and `UpdateSurface` refuse a surface of another
device with `D3DERR_INVALIDCALL`, as `GetRenderTargetData` and
`SetRenderTarget` do, and settle their system-memory source or destination at
the entry point, before they borrow the device; `SetCursorProperties` holds no
borrow of the device across the bitmap's lock or unlock. `UpdateTexture`
accepts a source of another device, as D3D9 does. That source, and a texture
bound on, or moved to, another device, settles on the device whose frames carry
its copies, outside that device's lock. A device's final `Release` settles the
copies of every texture it still holds before it detaches them. A settle that
gets the device's error while the copy's frame is still unfinished leaves the
memory to the lease, which the device ends only once the GPU is done with it,
and leaks the outcome slot the submission stores into. A failure before the
frame was submitted leaks the slot too, since the settle does not tell the two
apart.

The call refuses a source or a destination of another device, and a locked or
DC-held destination, with `D3DERR_INVALIDCALL`, and a failed device answers
with its error. A copy that fails after the call has returned is answered
`D3D_OK`: a source the encoder cannot resolve, a destination it cannot wrap in
a buffer, a resolve the submission declines, a copy whose geometry it refuses,
or a submission that fails on the GPU. The destination reads what its memory
held before, with one log line: the settle's for a refused copy, the frame's
own failure line for a submission the GPU failed. A destination nothing had
written is zeroed when the copy is queued, so it reads zeros then.
`failed_submit_seq` is not consulted: it is a running maximum, so a later
frame's failure would count against a copy that finished.

## Upload order and retirement

Texture and buffer uploads form an ordered prefix before the application's render passes.
A texture upload that requires a render pass carries the preceding upload blits in its
`leading_blits`; preservation copies and subsequent uploads therefore keep their API order
across both encoder kinds. Blits after the final upload render pass form a final blit-only
descriptor in the prefix. `SubmitDescription.upload_pass_count` counts that prefix, and
the unix side rejects a count beyond the supplied pass list.

The prefix executes in the upload command buffer, committed before the draw command buffer
on the same queue. Its completion handler advances `upload_coherent_seq` only after every
staging read in the prefix finishes. The draw buffer executes the remaining passes and
advances `coherent_seq`. Both buffers retain their encoded Metal resources, and
`FramePayload` owns all command, descriptor and inline-byte backing until submission
returns. Mip generation after an upload stays in the upload prefix; generation after an
application render-target write or `StretchRect` remains ordered among the application's
passes.

Two kinds of Metal buffer the submit thread creates are reused across submissions rather
than allocated per use: the upload ring (`metal/transient.rs`) that inline indices and inline
vertex streams past `SET_BYTES_MAX` are copied into, and the private planes a depth transfer
stages through (`PlanePool` in `metal/depth_transfer.rs`). Both live on the device record and
stamp each use with the submission's sequence and the command buffer it went into, upload or
render. A region is written again only once the counter of every command buffer that read it,
`upload_coherent_seq` or `coherent_seq`, has reached the stamped sequence; the ring only
appends to a chunk in flight and starts one again from its first byte after that point, and a
plane set may also serve a later transfer in the same command buffer, whose encoders Metal's
hazard tracking orders. A submission without a sequence gets pools of its own, dropped with
it, since nothing it used could ever be seen to retire.

A third buffer, the present buffer, is committed by the presenter after the render buffer
and advances a unix-side per-device counter, `present_retired`, kept on the presenter state
because nothing on the PE side reads it. It registers in the same in-flight map as the
other two, under that counter's address, so the one retirement wait serves presentation
too; the presenter's idle wait is the only caller, and it targets the last present buffer
the presenter committed rather than the last packet it consumed: a packet dropped for an
occluded window or a nil drawable has no buffer, so nothing retires its sequence and the
counter never moves for it. A present the GPU kills is logged by its
completion handler and never touches `failed_submit_seq`, so no upload is re-issued for
it. A snapshot buffer, one blit of the back buffer into a slot, precedes a frame's upload
and render buffers on the queue when the pending present had to be copied. Every buffer
registers at its commit and never before, so a submission that fails midway leaves nothing
registered that never commits.

## Retirement counters are exact

Every command buffer retains the Metal objects it references, so no wrapper, texture or
pipeline is deallocated while a buffer that names it runs. What a retaining buffer does not
keep is the allocation under a `bytesNoCopy` wrapper. Game-accessible vertex,
index and texture staging pages remain PE-owned; private repacks, visibility
buffers and encoder scratch are native-owned. The owning runtime recycles
backing only after every command buffer that read it has individually ended.
A native wrapper's final guest-lease notification permits PE to release its
original owner; it never transfers allocator ownership to Unix. The lease of
a queued readback's destination has no reader: the copy writes the pages, and
a CPU write to them settles the copy first, so it stays in place.

Texture staging pages are recycled through the process-wide page-box pool
(`windows/core/src/page_box_pool.rs`), in a staging lane beside the VB/IB
lane. A staging box parks there once its last owner drops it: the texture at
release, at a rename (a `LockRect` or a CPU write such as `UpdateSurface`,
`UpdateTexture`, `ColorFill`, `GetDC` or a read-back into a level an upload
still reads; see "CPU writes over a queued upload" below) or after its upload,
or an upload lease at retirement, whichever is last. The next `CreateTexture` or rename of
the same padded size pops it before it allocates. Both lanes share
`memory.pageboxPoolCapMB`, and the staging lane may park at most a quarter of
it (`STAGING_SHARE_DIVISOR`, 32 MiB at the default 128 MiB), so staging cannot
crowd out the buffer backings. Encoder shutdown frees every parked staging
box, and a texture detached from its device drops its staging instead of
parking it. A box the pool has no room for at a texture's final release, or
when the lease of its last upload retires, is not freed there, since a program
may drop thousands of textures in one frame: it waits in
`page_box::DeferredFrees`, and each `Present` frees `FREES_PER_PRESENT` of them.
Every fresh page box first frees waiting ones of at least its own length. A
failed allocation, the retention cap, encoder shutdown and a `Reset` that
reaches the encoder (`encoder_reset`) free them all. The textures `pool` row of the `PERF=1` summary counts the lane's
hits and misses.

A default-pool 2D render-target texture keeps no staging at rest: its levels are
released at creation and claimed for the GPU, and the first CPU path that needs
a level (a `LockRect`, a `GetDC`, a CPU copy into or out of it) reads it back
into fresh pages, which the level then keeps (`staging_lazy_class` in
`windows/core/src/texture_staging.rs`). An opened shared texture joins the
class whatever its usage, since the other runtime draws into its storage
(`drawn_on_gpu`). The passes that draw into a render target write only its
Metal texture, and nothing records when the other runtime last drew into a
shared one, so every later CPU read of a level (a `LockRect`, a `GetDC`)
reads it back again, unless the level holds a CPU write no upload has carried
yet, whose staging is the newer copy. A CPU write into such a texture (an
`UnlockRect`, a `ReleaseDC`, an `UpdateSurface` or `UpdateTexture`) does not
wait for the level's next sampling bind, which would put it at the head of a
later frame and over every pass drawn into the target since: it uploads at
once in application order (`publish_gpu_drawn_write`), and `SetRenderTarget`
publishes any write a texture level it binds still owes. A render-target
texture created at the reported back-buffer size is rasterized at
`render.scale`, so its Metal levels are smaller than the staging that holds the
write. Its upload carries the written rect's rows instead of the staging, as
the colour region update an `UpdateSurface` into a scaled render-target surface
sends (`schedule_resampled_upload` in `windows/d3d9/src/texture.rs`): the rows
land in a scratch at their own extent and the blit quad resamples them into the
rect's rasterized counterpart, leaving the texels around it as the GPU holds
them. A lockable render-target surface's `UnlockRect` and `ReleaseDC` send the
same region update over the whole surface (`lockable_rt_upload` in
`windows/d3d9/src/surface.rs`), at any scale, so a write after a
`D3DLOCK_DISCARD` lock, which reads nothing back first, still lands after the
draws before it and under the draws after it.

An upload reads its level's staging through a `bytesNoCopy` wrapper. The
wrapper's keepalive is the native owner of the pages, adopted from the upload
lease that delivered them, and that lease cannot complete while the wrapper
lives, so the PE side keeps the pages too. The encoder retires the wrapper
behind the submission that carries the upload, in every pool and for every
cube face: most levels are uploaded once, and a wrapper kept for the texture's
life would hold staging the PE side drops after the upload, and would be
destroyed together with those of every other level when a game releases many
textures at once. The emptied slot remembers the backing's address and length,
and when a later upload wraps that same backing again, the level is rewritten
in place and its wrapper stays cached: one extra wrapper per backing, not one
per upload. A kept wrapper retires when the level's backing changes, when an
upload of the level is replayed after an aborted submission, or when the
texture is destroyed. A replay's own wrapper always retires behind the
submission that carries the replay. The PE side drops a level's staging at the
`Present` after its upload, only for a level it can do without and only when no
newer upload of the level overtook that answer, so a level rewritten every
frame keeps its staging.

### CPU writes over a queued upload

An upload reads its level's staging pages from the draw that schedules it
until the GPU has copied them and the encoder has acknowledged the copy, a
replay after an aborted submit included (`PageBox::has_readers`). A CPU write
into those pages changes what the upload carries, so every writer gathers the
same facts about the pages (`staging_write_facts` in
`windows/d3d9/src/texture.rs`; a `LockRect` gathers them only once it finds a
reader, since without one it writes in place whatever they say) and asks one
rule, `decide_staging_write` in
`windows/core/src/texture_staging.rs`: in place when no upload reads the
pages, or when every upload that does belongs to the frame being recorded and
no GPU operation on the texture was recorded since, since nothing that could
see the old bytes exists yet. Otherwise the write moves to fresh pages, bare
when it covers the whole level and carrying the level's bytes when it does
not. A `LockRect` follows the same rule for a partial rect
(`decide_lock_action`); a whole-level lock always preserves under a reader,
since the game may read every byte through the pointer, and a compressed rect
off the block grid does too, since the encoder widens its read to the level.
`D3DLOCK_NOOVERWRITE` is not a texture lock flag in D3D9 (it is defined for
vertex and index buffers). `honoured_lock_flags` drops it from the
`LockRect` of a 2D texture level or a cube face, whether it comes through the
texture or through the level's surface, so such a lock is served as a plain
one and follows the rule above. A volume `LockBox` and the lock of a surface
no texture backs never read the flag.
Writes into a render-target, depth or shared texture and read-backs from the
GPU move whenever an upload still reads the pages, one of the frame being
recorded included, and a level the game holds mapped is always written in
place.

A game that rewrites one scratch texture in part between draws, a sprite per
character, would then copy the whole level on every lock, because each draw
schedules an upload of the rect the lock before it wrote. So a level that has
needed such a preserve is marked (`snapshot_staging`), and from then on each
partial upload of it copies its box into the device's upload-snapshot arena
(`windows/core/src/upload_snapshot.rs`) when it is scheduled. That upload
reads the copy, not the staging, so the next lock finds no reader and writes
in place: the level pays one preserve, then a box-sized copy per upload. The
snapshot's rows are 16-byte aligned for the formats the upload pass widens and
at least the device's linear texture alignment otherwise, so a blit never
takes the CPU repack. A snapshot of a box never costs more than the
whole-level copy a rename would, so any box whose padded rows fit one chunk is
taken. Whole-level boxes, volumes, depth formats and planar levels keep reading
the staging by design, and so does every texture that never needed the
preserve; a marked level's box off the compressed block grid or over a chunk
reads it too, which the summary's `snapshot` row counts as `declined`, since
the next partial lock of that level renames it again.

The arena is a queue of 256 KiB PE page chunks, at most 64 of them (16 MiB,
sized in `MAX_CHUNKS` from the frames a chunk stays read in a window that
presents), allocated as a workload first needs them. A snapshot is appended at
the next 16-byte offset of the active chunk; a chunk that cannot fit one goes to
the back of the queue, leaving its tail unused, and the chunk at the front
starts over from offset zero once `has_readers` says nothing reads it. Otherwise
a new chunk is allocated. At the cap, the upload waits for the oldest chunk
rather than reading the staging, since one wait frees a whole chunk of snapshots
while reading the staging costs a whole-level copy at every later partial lock
of the level. Each chunk carries the submit sequence of the frame that wrote its
newest snapshot, and the API thread hurries presentation and asks the encoder
(`EncoderControl::RetireUploads`) to wait until the draw and upload command
buffers through that sequence have retired and to release the blit-source reads,
the retention entries and the acknowledged upload jobs that held the chunk, then
writes again. A chunk the frame being recorded still reads is never waited for,
since nothing has submitted that frame: the upload reads the staging, which logs
once and counts as `recording`. A write that still finds no room after the wait
(an upload replayed after an aborted submit keeps its read) reads the staging,
and the arena does not ask for a second wait on the same sequence; that, and a
chunk the allocator refuses, log once and count as `full`. The summary's
`snapshot` row shows the waits and the time they blocked. The chunks are not a
ring stamped by submit sequence because an aborted submission's sequence retires
while its uploads still wait to be replayed from the same bytes, and they are PE
pages, not native memory like the encoder's upload ring for inline draw data,
because the upload record, its page lease and its replay already carry PE pages
across the boundary: a snapshot reaches the encoder exactly as staging does,
under the record's `SNAPSHOT` flag with its `source_offset` into the chunk. The
encoder caches one wrapper per chunk, keyed by the chunk's page generation, and
notifies and retains only the snapshot's span of it.

Page allocation is infallible: a box the allocator refuses ends the process,
because past creation there is nothing to give back that the retention cap and
the pool have not already bounded. The one exception is the system-memory copy
a resource gets when it is created, the staging of a texture, cube, volume,
dynamic depth texture, lockable render target or system-memory offscreen plain,
and the backing of a vertex or index buffer: that allocation is fallible, and a
create whose copy cannot be allocated answers `E_OUTOFMEMORY` with no object,
as D3D9 does. A rename, a re-created staging, a read-back page and every other
later allocation keep the infallible contract, except a chunk of the
upload-snapshot arena: one the allocator refuses leaves the upload reading its
staging, as a full arena does.

Metal documents that one queue executes its buffers in commit order, and consecutive
buffers may overlap on the GPU; it documents nothing about the order their completions are
reported in. So no counter may stand for a buffer that has not itself ended. Each
registered buffer, draw, upload or present, stays in the device's in-flight map until
`command::retire_finished` retires it: from the oldest entry of its counter, each one only
once its own status is `Completed` or `Error`, recording an abort before the counter moves
past it, all under the map's lock. A counter's value is therefore the highest sequence up
to which every registered buffer of that counter has ended, whichever order the handlers
ran in, and a late handler of an entry already retired writes no PE memory. A buffer
released uncommitted, on a failed encode, runs its completion handlers too; they return at
once, since it never ran.

The waits follow the same rule. `wait_for_gpu_retire` waits for every registered draw
buffer up to its target and every upload buffer up to the same sequence, each by itself,
and publishes only what ended; the presenter's idle wait and a failed submission's cleanup
do the same for their counters. The encoder's retention drain gates on the lower of
`coherent_seq` and `upload_coherent_seq`, since a staging wrapper or repack plane may be
read by the upload buffer alone; a submission that has no upload buffer is published on the
upload counter as soon as no upload buffer is in flight, so the lower counter keeps moving
through frames that upload nothing.

## Texture attachment and sampling views

`TextureViews` carries linear and sRGB attachment handles separately from
linear and sRGB sampling handles. Identity-swizzled textures alias the existing
handles. A render target with a channel swizzle keeps renderable attachments
and pre-creates sampling views over the same storage. Bind getters load these
resolved handles directly; they do not create or discover views while drawing.
The creation batch owns one retain per distinct non-null handle, even when
several roles alias one native object.

Pass analysis resolves all views through one view-to-resource map. Its reverse
sRGB map contains only renderable attachment views. Release and rename detach
attachment selection immediately, while forward aliases survive final store
and clear-coalescing decisions until the existing GPU retirement boundary.
The retirement walk removes each alias before destroying its native object.

A rename (an upload into a texture an earlier draw of the submission sampled,
`rename_sampled_texture`) does not destroy the version it replaces. The
version waits in the retiring queue of `TextureVersions`
(`windows/core/src/texture_versions.rs`) under the submission that last named
it, and the retention drain pops it under the drain's own gate, the lower of
`coherent_seq` and `upload_coherent_seq`. It then leaves every handle-keyed
record through `retire_texture_handle`, exactly as a destroyed texture does,
since the next rename of the same texture takes the newest such spare instead
of allocating, keeps its views and registers them again, and nothing may
answer for it from before. A spare no rename takes within 8 submissions of
being parked is destroyed, which sizes the pool to the demand: the busiest
measured scene retires about 134 MiB of versions a frame in one submission and
parks them one to eight submissions later, while a 256 MiB cap there destroyed
and reallocated about 110 of its 267 renames a frame. The spares are capped at
the smaller of 1 GiB, the age bound's worst case in that scene, and an eighth
of the device's `recommendedMaxWorkingSetSize` (about 683 MiB on an 8 GB Mac),
read once when the device is created. When the GPU memory the process has
allocated, sampled once per drain, passes three quarters of that working set,
nothing parks and spares are destroyed oldest first until what waits to be
destroyed covers the excess. A version of a released texture or of a changed
shape is destroyed too. Those destroys wait in a queue the drain takes a batch
from: the average queued per drain over the last eight drains plus an eighth
of the queue, at least 64 versions. A steady stream leaves as fast as it
arrives and a burst, which took 6 ms in one drain, spreads over about five
drains; a queued version was popped after its submission settled and has left
every record, so nothing in flight names it. `Reset` and shutdown queue every
spare, retiring version and pending destroy before their GPU-idle wait. A
texture with no spares and no rename for 120 submissions stops being tracked,
its write history with it, and its next rename starts it over.

A reused spare still has to receive what the texture changed after it retired.
For a 2D or cube colour texture whose application usage is neither render
target nor depth stencil, D3D9 leaves few writers: such a texture cannot be a
render target or a `ColorFill` destination, and only an extended device copies
into it with `StretchRect`, as a whole surface of one format and size. Those
textures keep a write counter and, per slice and level, a grid of at most 32
by 32 tiles of at least 16 texels holding the counter of the last write that
touched each tile. Emitted uploads, their replays after an aborted submission,
the whole-level fallback of a compressed rectangle off the block grid, mip
regeneration (levels 1 and up) and every `StretchRect` into a texture level,
with the mip regeneration that follows it on an `AUTOGENMIPMAP` texture, stamp
it. A version records the counter when it retires, and the preserve copy into
it covers only the tile-aligned bounding box of the tiles stamped later, so
every version is still a complete snapshot. A version that was live through an
aborted submission, a fresh allocation and every other texture kind take
whole-level copies. Builds with debug assertions check the attachment setters
and the `ColorFill`, region-update and colour write-back writers against the
handles of such textures and stop on a write the history would miss. In the
`perf-kv` line `tex_reorder` still counts every rename, `tex_destroy` falls by
the renames a spare served, and the allocations and copies saved show in
`enc_op` and `gpu_upload`.

## The device record the wire names

`CreateCommandQueue` builds one record per D3D device on the unix side (`metal/record.rs`): the `MTLCommandQueue` and its retain, the presentation state the presenter thread and the submit thread share, and the device's presented-cadence probe. It hands the PE side a `DeviceRecordHandle` for it, which `DeviceInner` keeps and every later thunk that acts on that device carries: a submission, the wait-policy and idle-wait barriers, the creation-time clears, a read-back, and the `DestroyCommandQueue` that gives the handle back and frees the record. The unix side resolves a device by dereferencing what the caller holds, so nothing indexes devices by address and no `MTLCommandQueue` pointer rides the wire for the PE side to outlive.

The record's `Arc` is what orders its teardown: the presenter thread holds one while it runs, so the queue's retain, which the record releases when it drops, outlives the thread whatever the PE side does with its handle. A thunk that names a record already destroyed, or a device whose creation failed, returns without touching Metal, and what it answers depends on what the caller loses: a call that can simply be dropped warns once and reports success, while the retirement and present-idle waits, which a read-back, a `Reset` and shutdown are ordered by, log every occurrence at error level and report `STATUS_UNSUCCESSFUL`, so the PE side logs that the wait it asked for did not happen instead of continuing as if the GPU had caught up.

## A shared texture is opened inside `CreateTexture`

Under Wine, an extended device's default-pool `CreateTexture` whose
`pSharedHandle` slot holds a handle opens a texture the Direct3D 11 runtime of
the same process shared. Every other texture gets its Metal storage from the
encoder, when its creation record arrives after `CreateTexture` has returned.
An open cannot wait for that: the call has to answer with the texture or with
a failure the application can act on. So the open runs inside the call, on the
API thread, and the encoder adopts what it found later.

The handle is a D3DKMT global handle, whose resource carries the other
runtime's record of the texture as private runtime data: its extent, format,
keyed mutex and the name its storage's Mach port is found under
(`mtld3d_core::shared_texture`). `shared_resource_runtime_data` reads it
through gdi32 under `windows/d3d9/src/platform/`, where every Win32 import
lives. Every D3DKMT resource call names a device, so the read opens a D3DKMT
device and destroys it before it returns: nothing stays open between creates,
and a failed read is tried again by the next one.
`windows/d3d9/src/shared_texture.rs` checks the record against the create and
sends the `OpenSharedTexture` thunk (`OpenSharedTextureParams`: the device
record, the texture id, the create's extent, D3D9 and Metal format and usage,
and the service name).

The unix side (`metal/shared_texture.rs`) resolves the name to a send right,
makes an `MTLSharedTextureHandle` over the send right and an `MTLTexture` over
that handle on the device's `MTLDevice`. A name of the form
`DXMT_shared_v2_<broker>_<id>` is requested from the broker port the other
runtime registered with the bootstrap server under the name's first 31 bytes,
which answers with the port it publishes under `<id>`
(`request_shared_port` in `mach.rs`, with the messages); any other name is the
port's own bootstrap registration and is looked up. The
`MTLSharedTextureHandle` is made with
`initWithMachPort:`, which is not in Metal's headers; the class is probed for
the selector before use, so a macOS without it refuses every open with a
logged line instead of raising. Storage that is not the 2D, single-level,
single-sample `Private` texture of the create's extent and format, or lacks
the usage the create needs, is refused. What passes is filed in the device
record's `SharedTextures` under the texture id.

The table holds one retain per open, from the open until the texture's destroy
record reaches the encoder (`destroy_cached_texture`, after the cache removal).
That record follows every use of the texture in the device's frame stream, so
a texture drawn and released in one frame keeps its storage for that frame's
draws. A device record that drops, a failed device's or at teardown, releases
what is left; an extended `Reset` touches nothing. The encoder adopts the
storage by taking a retain of its own each time it creates the texture from
its creation record (`adopt_shared_texture`), so a create that finds no entry
fails, logs its reason once and is asked again at the next use. The other
runtime goes on drawing into and reading that one storage at the extent it
created, so the encoder never clears it at creation, never renames it for an
upload into a texture a draw of the frame sampled (the upload takes the
ordered path instead), and keeps it at the identity scale under
`render.scale` and `render.panelFit`.

CPU access treats the texture as drawn on the GPU (`drawn_on_gpu`), as it
does a render-target texture: it starts without staging, and every CPU read
of its level reads it back first. A CPU write never lands in place on pages an
upload still reads, unless the game holds the level mapped: it moves to fresh
pages, even when that upload belongs to the frame being recorded. Every write
is uploaded in application order. Nothing orders the two runtimes' GPU work on
the storage: each submits to its own command queue, and Metal orders no work
between two queues. The application orders it with what each API gives it, a
Direct3D 11 flush or event query and a D3D9 read-back or query, as an
application written for shared handles on Windows does. The storage is filed
with the device that opened it, so on another device the texture has none
and draws nothing, warned once.

### A shared texture is created the same way

A slot holding null on the shapes an open takes (one level of A8R8G8B8 or
X8R8G8B8, usage 0 or `D3DUSAGE_RENDERTARGET`, through `CreateTexture` or a
default-pool `CreateOffscreenPlainSurface`) creates a shared texture, in the
same call, after every check a create without a handle makes:

1. The `CreateSharedTexture` thunk (`CreateSharedTextureParams`) makes the
   storage on the device's `MTLDevice` with `newSharedTextureWithDescriptor:`,
   a `Private` render target, takes its handle's Mach port and publishes the
   port with the process's broker (`mach/broker.rs`). It clears the storage
   to transparent black on the device's queue and waits for the clear on the
   GPU (`clear_new_color_texture_and_wait`): another device's queue may read
   the storage as soon as the handle is out, and nothing the application
   holds orders this internal clear before that read. The clear runs on the
   device's frame queue, so the wait also covers the command buffers
   committed ahead of it, at most the frames in flight (the frame latency,
   three by default); a shared create happens when a resource is made, not
   once a frame, so it takes no queue of its own. The storage is filed in
   `SharedTextures` with its broker id, and the thunk answers the
   `DXMT_shared_v2_<broker>_<id>` name.
2. `windows/d3d9/src/shared_texture.rs` builds the record an open reads
   (`export_record`) and `create_shared_resource` creates a D3DKMT resource
   carrying it, through `D3DKMTCreateAllocation2`. The resource's global handle
   goes into the slot.
3. The texture keeps the D3DKMT resource and the device it was created on
   until its final release. That release first sends the
   `RevokeSharedTexture` thunk (`RevokeSharedTextureParams`), which revokes
   the broker id at once, so a request for the name is answered with nothing
   once `Release` returns, then destroys both. Destroying the resource alone
   does not end the handle under Wine: the server hands out D3DKMT handles as
   inheritable, so every process created with handle inheritance while the
   texture lived keeps the resource, and its global handle and record, until
   it exits. An open of the handle then reads the record and finds no
   storage. The destroy record, which follows the frames that use the
   texture, releases the storage's retain.

The broker serves the DXMT v2 protocol: a 32-byte request carrying the id,
answered with a copy of the published send right. It registers with the
bootstrap server under a random name at the first export, on a thread of its
own (`mtld3d-share-broker`) that lives for the process. An export that fails
at any step leaves the slot null, warned once, and the create still succeeds. Every other default-pool create with a slot
holding null is created unshared the same way, as DXVK does.

## One attachment record per device

D3D9 allows several devices per process, and the e2e suite creates two live ones. Everything the display decides for one device's window therefore lives on a per-device record on the unix side (`metal/macdrv/attachment.rs`), not in process statics: whether the layer carries the HDR configuration, the live EDR headroom, the present throttle, the window's occlusion, the backing scale published to the PE side, the screen's panel size and frame that cap the drawable, and the present-geometry streak that gates the MetalFX route. `AttachMetalLayer` registers the record, keyed by the raw address of the metal view it created, which is the handle the device's later thunks already carry: the presenter looks its record up by the `present_view` each packet carries, once per present, `DestroyCommandQueue` retires it by `view_handle`, `SetDisplaySyncEnabled` finds it by `layer_handle`, and `SetCursorOverlay` names it by the `view_handle` it carries. A thunk whose view has no record warns once and, for a present, uses the defaults a session on no display would (not occluded, headroom 1.0, no throttle, the shader route).

The record is live exactly while it is in the registry map. The view and layer addresses and the three PE-side sink addresses it holds are valid only then: `DestroyCommandQueue` unregisters the record before it retires the view, and the PE side drops the box behind the sinks (`DisplaySinks`, owned by the device's `CursorState`) after that thunk returns. So every dereference of one of those addresses happens inside a registry helper that holds the map's lock and checks the record is still the one the map holds for its view, by `Arc` identity rather than by key, so a view address the allocator hands out again names a new record. The lock is held for a lookup plus one retain or one atomic store, never across `AppKit` work, and is taken nowhere else. Outside those helpers a record is plain data (atomics and immutable words) that the main-thread observers, the presenter thread and the API thread read freely.

The layer Wine creates for a metal view is winemac's `WineMetalLayer`, a `CAMetalLayer` whose `nextDrawable` reads the view's `superview` and `window` and posts the present of the client surface the view sits in, which has Wine show that surface's cocoa view and hide the window's other one. The presenter calls `nextDrawable` on its own thread, so that override walked `AppKit` off the main thread on every present into a visible window. Attach therefore turns the layer into the plain `CAMetalLayer` it extends, on the main thread (`metal/macdrv/wine/client_surface.rs`): the subclass adds no instance variables and overrides nothing else, and a layer of any other class keeps it, warned once. A layer is classed by the class it reports through `-class`, which a key-value observer's subclass leaves at the class observed: a plain layer under an observer counts as plain, and a `WineMetalLayer` under one keeps the observer's subclass, warned once, since changing its class would remove the observer's. What the override did is done by attach and teardown instead, on the API thread, a Wine thread: attach reads the client surface the view sits in on the main thread and the record holds a reference on it, taken while Wine's window data lock keeps the surface alive whenever the view came through `get_win_data` (a kept view reused in place relies on the device window staying valid for the attach), and win32u's `client_surface_present` shows it once when the device attaches, a present that also has win32u set the surface's frame and superview, and after that only once that surface's own device has submitted a frame. Wine showed the surface of whichever device presented last; the window now shows the surface of the newest device attached to it, and a window a device leaves goes back to the device still on it rather than keeping the departed device's last frame, provided that device has drawn. The override also put the surface right after Wine changed it, on every present: some Wines hide the client view whenever they flush the window surface, and leave the surface out of the updates a window resize makes (win32u sizes it to the client rect only when it is presented). So the device asks for `client_surface_present` again at its next `Present` whenever either happens. On the main thread, a key-value observer on the client view's `hidden` (`metal/macdrv/wine/client_view_watch.rs`, installed by attach, removed by teardown) sets a request bit in a PE-side word of the device's `DisplaySinks` when Wine hides the view of the newest device on its window; the device window's procedure sets another bit, for every device on the window, on a `WM_WINDOWPOSCHANGED` that can move the client area, which arrives once Win32's rects are final, unlike a notification Cocoa posts for its own resize. A third bit, `ATTACHED`, is set by every attach, so the device's first submitted frame asks too. A winemac that keeps a client view shown across window surface flushes does so once the surface was presented while its view was hidden, or presented again after the present that attached it. So the present after a device's first submitted frame is what keeps the flushes after it from hiding the view; a flush before that frame still hides it, on purpose, and the window shows its window surface until the device has drawn. The same rule is why nothing presents a surface early: a present before its device has drawn would keep a view shown whose layer holds nothing. A kept view reused in place is the one exception: its surface is the previous device's, which Wine already counts as presented, so from the attach on a flush keeps the view shown over the parked layer's last frame until the new device's first frame replaces it. `Present` takes the word only after the frame was handed to the encoder, so a `Present` that submits nothing (a device that needs a `Reset`, a failed submission) leaves the request for the next one, and only a set word costs anything: one `PresentClientSurface` thunk on the API thread. The unix side reads that thunk as the device having drawn (`Attachment::note_frame_submitted`), and presents the surface of the newest device on the window only once that device has: a teardown, or another device's request on the same window, that finds the newest device not yet drawn presents nothing and leaves the surface to that device's first frame. The cocoa view's field is read under either name a Wine gives it (`d3dmetal_client_surface` in CrossOver, `dxmt_client_surface` in the WineAndAqua fork); on a Wine where neither exists, or win32u lacks the surface exports, attach leaves the layer its override rather than present without anything that shows the surface.

While Steam's overlay (`gameoverlayrenderer.dylib`) is loaded in the process, a metal layer answers its `colorspace` getter with a named space when its own has no name (`metal/macdrv/steam_overlay.rs`, both hosts). At a commit that presents a drawable, the overlay passes the name of an HDR layer's colour space to `CFStringHasSuffix` without a null check, and the extended-linear copy of a display's own profile, the HDR layer's default space, has none. The layer keeps that space, so the picture is the same: a plain `CAMetalLayer` becomes a subclass that overrides the getter alone, and a layer of another class (a `WineMetalLayer` that keeps its override, a key-value observer's subclass) keeps the class, which gets the getter. That changes the answer of every instance of the class in the process: with `WineMetalLayer` every Wine metal view, with an observer's subclass every observed plain `CAMetalLayer`. The setter and the compositor do not go through the getter; the cursor overlay, which mirrors the layer's space, reads it past the answer (`real_colorspace`). The library can arrive before the first device or after it: Steam asks dyld to insert it at launch, and a Wine loader signed so that dyld ignores that request gets it by `dlopen` when the game first brings up the Steam client, which can be while a device presents, with the overlay's hooks installed around the layer that exists. dyld's add-image callback, registered by the first attach, reports both. Attach covers its layer when the library is loaded already; a later one is reported on the loading thread before its initializers run, and the layers of the live records are covered there. Without the library, no layer is changed.

A retired metal view is kept, not released (`retire_metal_view` in `metal/macdrv/wine.rs`). Wine creates a client surface with a cocoa view of its own for every `get_win_data`, and a metal view in it for every `macdrv_view_create_metal_view`, so a device that goes through Wine gets a new `CAMetalLayer` every time; the kept view is instead handed to the next device that attaches to the same `HWND`, without going through Wine, and attach configures its layer exactly as it would a new one. The layer is kept because Metal's per-layer frame metrics, the GPU time the Metal HUD shows, follow the layer: a `CAMetalLayer` created later in the process reports no GPU time for its frames until it has presented more of them than any layer before it did, while a command queue replaced behind an unchanged layer leaves the metric intact. A few views are kept (`KEPT_METAL_VIEWS`, one per window, the oldest displaced and released when the park is full), and parking a view drops its layer's drawable pool, which is the window's size and which nothing presents into while the view waits: `CAMetalLayer` has no call that empties the pool, but writing `drawableSize` does, so the park writes the smallest size Metal takes and attach puts the layer's own geometry back with the rest of its configuration. What a parked layer still holds is the surface it last displayed. The park also hides the view (`prepare_parked_view`), leaving it in its client view and its window: the client view draws nothing of its own, so a window whose device is gone shows Wine's window surface rather than the departed device's last frame, and a winemac that keeps a client view shown across window surface flushes while a metal view presents through it treats a hidden metal view as absent and hides the client view on the next flush, as it does any other. A window going back to GDI drawing after its device shows that drawing, and a window between two devices shows its window surface until the next device attaches. The view stays in the window rather than leaving it so that nothing changes for the layer but its visibility: it keeps its identity and its place in the window's layer tree, which is the state the kept layer's per-layer frame metrics were checked in (whether hiding and showing the view leaves the Metal HUD's GPU time intact has not been measured), and the window's retina-mode walk over its subviews still reaches it. The same hop marks the window's content view for display, so Wine draws the surface image again that the display refresh may have taken off it while the view covered the window's content view (below). Attach shows the view again in its first main-thread hop, before it presents the view's client surface. A kept view is reused inside its `HWND`'s Cocoa window (`macdrv_get_cocoa_window` says which window that is now, and none for a destroyed handle). One whose handle has no window any more is not released but moved into the next window that attaches with no kept view of its own (`adopt_metal_view`), which is what an application that destroys its device window between two devices and creates a new one needs for its layer to follow: Wine creates the client surface for the new window as for a new view, a synchronous call through Wine (`macdrv_view_get_metal_layer` on the kept view, which doubles as the check that it still carries the parked layer) orders the move after that surface's own queued frame, superview and unhide requests, since Wine's main-thread request queue runs in order and its synchronous calls ride it, and the view then takes the place in the surface's cocoa view `newMetalViewWithDevice` gives a new one: the client view's bounds, its subviews resizing with it, below every other subview, and the window's `windowDidDrawContent` through a local `WineWindow` binding, after which Wine treats the window as having content. A missing Cocoa window for an HWND alone does not establish an orphan: a live child HWND has no Cocoa window of its own, so the parked view must also be detached or hosted by a closing Wine window. The host check retains the view under the park lock on the main thread after verifying the snapshot still names the current slot, then releases the lock before walking AppKit; taking the slot checks its sequence again. The park lock is never held across a Wine call or a main-thread hop; `macdrv_get_cocoa_window` is called on the API thread only, since Wine holds its window-data lock across a synchronous main-thread request while it destroys a window. A kept view whose handle still has a window, on screen or not, belongs to that window and is never moved. Attach turns off `AppKit`'s order-out fade on the window its view sits in (`order_out_without_fade`), and the park does again for a view that was in no window at attach: a window with the default animation behaviour is ordered out only when its fade ends, about a quarter of a second after it was closed, and a layer moved into another window before then never has a drawable displayed there, every presented handler reporting a `presentedTime` of 0 while the window reads visible. An application that destroys its window and creates the next one at once, as a game does on a video-mode change, moves the view within that time.

The MetalFX caches follow the same rule by another key: the scratch texture a readback resolve or a gamma-ramped SDR present writes into, and the `MTLFXSpatialScaler` that enlarges the frame, are both cached per command queue and geometry (`metal/upscale.rs`), the queue being the device identity every readback and every submit carries, and `DestroyCommandQueue` retires the queue's entries of both after its shutdown fence. Metal orders command buffers within one queue only, so a scratch shared by geometry alone let one device's resolve land between another's resolve and its blit, and each read the other's frame. A scaler is stateful on top of that, since its colour and output textures are properties the encode that follows reads, so a shared one let two devices presenting at one window size write each other's drawables; the cache lock is held across those property writes and the encode so that the separation does not rest on how many threads one device encodes from. Both caches are bounded per queue (`MAX_CACHED_SCALERS` and `MAX_CACHED_SCRATCH`, each sized for one window being resized, which walks through a new geometry for every size the window rests at), and so is the deferred release of an eviction: a scaler or scratch texture evicted by one queue is released from a completed handler on a command buffer of that same queue, which is the only ordering Metal offers.

A scaler entry also owns its Private output texture. The drawable is
framebuffer-only, which the scaler cannot write, so MetalFX always writes this
intermediate at the drawable's exact extent, with shader reads added to the
scaler's output usage, and a render pass in the same command buffer carries it
onto the drawable. In SDR the intermediate has the drawable's format and a
nearest-texel pass (`encode_exact_copy`) copies it. In HDR it has the back
buffer's format, and the BT.2446 pass tone-maps it onto the `RGBA16Float`
drawable (`upscale::encode_then`). The back buffer is always `BGRA8Unorm`, the
SDR drawable's format, so the two presents of one geometry build the same
scaler key and share one entry and its intermediate.
Only the entry a lookup lands on keeps its intermediate: the lookup moves
every other entry's output to the eviction list, so a queue holds one
drawable-sized intermediate however many geometries a resize walked through.
A detached output is released like an evicted scaler, once a later command
buffer of the same queue completes, and that queue ran the copy that read it
first. The intermediate never enters the separate scratch cache. Evictions
are retired on fallback submissions too. Scaler texture bindings are cleared
after encoding so idle cache entries hold no source texture. Both presents
scale the gamma-encoded frame in Perceptual mode. Tone-mapping at render size
and scaling the float result in HDR mode instead loses precision in the range
the tone map adds: measured on an M-series GPU at 2x, flat white came back
1.6 % low at a headroom of 4 and 3.2 % low at 15. A preparation, copy or
tone-map failure returns to the original source's SDR or HDR present shader.


A Reset that changes the pacing reaches the record through `SetDisplaySyncEnabled` on the encoder thread, whether it flips the vsync request (`IMMEDIATE` against the rest), only moves the frame-rate ceiling (`ONE` against `TWO`, `THREE` or `FOUR`, which the PE side resolves to the reported refresh rate over N and folds with `present.maxFps` into the one ceiling the thunk carries), or only moves the mode rate, the refresh rate a fullscreen vsync request names, which crosses as a field of its own (`mode_hz`). The PE side cannot fold the mode rate into the ceiling because whether it applies depends on the panel: the unix side paces at it only where the panel's rate is a whole multiple of it, two refreshes per frame or more (`mode_refresh_periods`), so the frame lands on every Nth refresh, and ignores it on any other panel, where a minimum duration would land on the refresh after it and present slower than asked. The thunk latches the new pacing on the record and queues that same reconciliation, so the throttle is re-derived on the main thread for the panel under the window within one present, the mode rate judged again for each panel the window reaches, and nothing on the encoder thread reads a screen. The native library's `mtld3d_set_max_fps` sends a new frame limit the same way: the device keeps the limit apart from its configuration (`DeviceInner::pace_with`), resolves the pacing from it and the stored present parameters, and queues it for the next frame, and a later Reset or attach resolves with the limit that was set.

The process-lifetime observers walk the records rather than a latch: the occlusion observer marks every record whose window posted the notification, and a real screen-parameter change reconciles every live record against the screen its window is on now. A record's window is not fixed at attach: Wine's Mac driver moves a client view, and the metal view in it, into another Cocoa window when the device window becomes a child (destroying its own Cocoa window) or moves to another toplevel. So every reconciliation, the one a present queues every `HEADROOM_REFRESH_PRESENTS` presents included, reads the view's window again, and when it changed points the record at the new one and reads that window's occlusion, which the observer only reports on a change (`follow_view_window`). A present skipped because the window is occluded still counts towards that reconciliation, so a view moved out of an occluded window into a shown one is found. What stays process-wide stays so on purpose: the screen-parameter filter and Wine's application delegate (a relationship with the one `NSApp`), the observer install latches, the cursor overlay (one system cursor, one overlay window), and the presented-cadence debug probe, into which two presenting devices interleave.

## The cursor overlay window

With `cursor.software` resolved on (it is off by default, and `auto` turns it
on under HDR), the PE side keeps a blank HCURSOR realized over the client area.
`SetCursorProperties`, `ShowCursor` and retargets reconcile the software sprite
and effective visibility, including unchanged hashes. Pixels are sent until
the Unix side acknowledges the upload; a rejected hash-only update gets one
full-pixel retry. Both cursor modes validate A8R8G8B8 format, dimensions,
scaling arithmetic, pointer and row pitch before reading the bitmap. The pure
validation lives in `mtld3d-core`; the PE wrapper balances each successful COM
lock with an unlock and preserves the previous cursor on rejected input.

An identical accepted request preserves pending retries but does not dispatch
another apply once that state has completed. The pre-commit observer and the
display observers continue reconciling it.
The overlay still reconciles its layer configuration and its window frame while
hidden or inactive, but defers pointer geometry queries until it can show a sprite. The
show resolves current geometry before presenting pixels and position together.
Hardware-only processes publish cursor visibility without creating an overlay
until a game places its cursor (below);
a native hide still wakes the main-thread pointer watch. The native build
publishes nothing, so its pointer watch finds no owner and never sets a
cursor. After any software sprite
has been accepted, hardware takeover retains the apply needed to clear previous
software content, including failed work.

The Unix cursor mutex publishes the attachment's `Arc` identity, mode, sprite,
visibility and request revision together. The sprite store, the overlay's
textures and completed images, the PE side's uploaded set and its HCURSOR cache
are all bounded to `CURSOR_SPRITE_CACHE_ENTRIES` least-recently-used entries: a
hash-only request for an evicted sprite is rejected and the PE side sends the
pixels again, and an evicted HCURSOR is destroyed once it is neither the realized
nor the thread cursor. Admission resolves the attachment
registry while holding that mutex. Unregister releases the registry lock before
detaching cursor state, and detach compares `Arc` identities, so an old device
cannot clear a new owner even if its view address was reused. Hardware takeover
clears the software sprite. Uploaded sprites remain content-addressed and shared
between devices; a native reconciliation owns one attachment and sprite snapshot
throughout its work. Metal allocation and pixel upload happen outside the mutex.

There is one stationary, borderless, click-through overlay window, one level above
the followed game window. It is an AppKit child of that window, so it follows
native fullscreen Spaces as well as ordinary desktops. Each reconciliation binds
it to the live attachment's window; device retirement detaches and orders it out.
AppKit's weak parent reference does not retain a destroyed game window. Cursor
show/hide still changes only the image, not window ordering. Its sprite sublayer
mirrors the game layer's actual pixel
format, colorspace and EDR setting, including handoffs within the same HDR/SDR
class. A device change rebuilds the command queue and texture cache. Changes to
sprite geometry, layer configuration, owner or relevant headroom invalidate the
rendered content. The overlay window has the game window's frame, not its
screen's: Mission Control outlines a window together with its children, and a
screen-sized child made that outline cover the screen. As a child it moves with
the game window, so only a size change or a new game window re-frames it; the
sprite is clipped at the game window's edges, a placed one (below) at the
picture's. Pointer motion changes the sprite layer position. Moving the window
itself per event would make AppKit resolve the cursor again and replace the
game's blank cursor with an arrow; the one re-resolution a re-frame costs is
undone by the native blank repair below.

The main-run-loop observer at before-waiting and exit, ahead of Core Animation's
commit, is the one place the cursor is reconciled. It reads the pointer position
and returns unless that moved or an apply was requested: the thunk, a detach, a
GPU completion, a present, an activation change and a headroom refresh each
request one. No event monitor is involved: Wine can consume captured mouse events
before AppKit's `sendEvent`, and a warp the game makes through winemac delivers
no event at all, but both run on the main thread and move the pointer, which the
next observer pass reads. Presents only request a coalesced check.

Before the first native mouse event, Wine may have accepted a Win32 cursor
without delivering it to macdrv: the server has not yet associated the stationary
pointer with a Wine window. AppKit can also replace the native image during focus
or window changes while Wine still records it as hidden. Both device and swap-chain
Present paths query `GetCursorInfo` in their shared frame submission code, only for
the device's foreground HWND. A changed native hide is
published through `CursorOverlayFlags::NATIVE_HIDDEN`, including when a game draws
its own cursor and never supplies a D3D cursor surface. This adds no cursor image
or Metal window for such a game.

`SetCursorPosition` moves the pointer, and the cursor follows it. That fails a
fullscreen game that hides the Win32 cursor, puts the pointer back in the middle
after every read and positions the D3D cursor itself: the system cursor is hidden
with the display count, and each move of the pointer reads as mouse motion. The
overlay draws such a cursor at the game's position, whatever `cursor.software`
says, and the pointer is left alone. The rule is one function,
`mtld3d_core::cursor::overlay_takes_position`:

- The device is fullscreen. Windowed positions are desktop coordinates.
- The D3D cursor is shown and has a bitmap. Without one there is nothing to draw,
  and the call moves the pointer.
- The Win32 display count is below zero. A thread that selected no cursor image
  is not a hide.
- The game calls `SetCursorPosition` in that state. A game that hides the Win32
  cursor for a mouselook and never positions the D3D one sees no cursor.

The count is read in the `SetCursorPosition` call, not taken from the last
`Present`, so the first call after a hide or a show acts on it. `GetCursorInfo`
answers it from memory Wine shares with the wineserver, with no request, and
returns the pointer position too, so it stands in for the `GetCursorPos` a move
makes first. Its cost is that call's: a wait for the main thread once the
pointer has not changed for 100 ms.

While the overlay draws the cursor, the PE side realizes the blank HCURSOR and
sends each new position with `CursorOverlayFlags::HAS_POSITION` and the back
buffer's size, one coalesced main-thread apply. The unix side maps the position
into the client area, inside the bars of a letterboxed mode. A layer around the
sprite clips it to that area: the overlay window covers the bars too, and a
cursor at the picture's edge, or parked outside it, must not show on them. A
Win32 show, seen at the next `SetCursorPosition` or `Present`, a
`ShowCursor(FALSE)` and a successful `Reset` give the cursor back to the pointer.
The overlay is told before the bitmap's HCURSOR is selected: Wine shows that one
from the main thread later, and an overlay pass still on the placed state would
put the native blank over it. Another bitmap keeps the placement. So does another
window in the foreground, because the count is read only while the device window
is the foreground window.

The main-thread pointer watch owns one native blank image. It selects that image
when the software overlay is visible or its software cursor is natively hidden,
only over the active, unobscured game client area and outside external captures.
It compares the current native cursor by identity so an unchanged blank needs no
setter call, while an AppKit replacement is repaired at the next reconciliation.
This does not move the pointer, synthesize input, or change cursor hide counts.
The image the
blank displaced is never put back: Wine selects its own cursor again on every
handle change, and what was displaced may be the arrow AppKit resolved for the
pointer rather than Wine's cursor. Device release
replaces an owned hidden blank HCURSOR with null before freeing it; visible
cursors still restore the window's class cursor.

Hardware cursor images and their hide/show transitions belong exclusively to
Wine. The sampled native-hide bit can lag behind a Win32 show; applying a blank
from that snapshot would overwrite Wine's restored cursor until pointer motion.

The hit test serves both cursor modes. While the cursor is shown or natively
hidden and the application active, the window a click at the pointer would land
on is read: the game window means the pointer is over the game, a window of this
process over it (a dialog) hides the sprite and needs nothing else, and a window
of another process inside the client rectangle is an external capture, such as
the screenshot tool, whose own window takes the hit the moment it appears. The
return of the hit test to the game window requests the existing null-then-set
kick through live attachment sinks, restoring Wine's native cursor after the tool
left the system one behind. The callback that asks for this kick uses the
attachment registry's lifetime checks.

Changed sprites are rendered offscreen with the cursor tone-map pipeline. GPU
completion wakes the existing observer; it never waits for scheduling or execution
on main. The completed, CPU-visible texture is copied to an immutable CGImage.
Managed textures receive a synchronization blit before that completion. The image
and current pointer position are assigned in one Core Animation transaction. A
cached transparent image represents hidden content, completed images are kept
per sprite hash, so hide/show and a return to an earlier sprite reuse them
without another GPU submission, and while a changed sprite renders the sprite on
screen keeps following the pointer with its own geometry.

The cursor's CAMetalLayer hosts images and keeps the layer's HDR controls
(`wantsExtendedDynamicRangeContent`, the colorspace); it never acquires or
presents a drawable. This leaves the game as the only drawable
stream eligible for Metal HUD selection. Disabling the HUD on a cursor drawable
layer is insufficient: it can still affect the game's HUD scale during device
recreation. The image-hosting window stays across attachment changes.

Submitted content is tracked separately from successful completion. Each submission
owns an atomic completion result and generation; a stale callback only updates its
own result, never the newer owner's state. Callbacks retain no PE pointers or native
UI objects.
Creation, allocation, encoding and completion failures leave the latest request
pending for existing event, run-loop or present opportunities. Reentrant callbacks
cannot settle a newer request, and failures do not start immediate retry loops.

The cursor log targets record rejected uploads, visibility blockers, input routes
(at trace level), layer configuration, submitted generations, completion and failure
stages. `scripts/cursor_transaction_probe.swift <output-directory>` captures native window
pixels and asserts the final visibility after coalesced clear/show bursts; the
output directory must already exist and screen recording access must be available.
`scripts/cursor_startup_probe.swift <app> <output-directory> <x> <y>` starts a
closed app with a stationary pointer and captures the system cursor as well as
the rendered scene before and after the first movement. The capture with the
system cursor excluded distinguishes a native arrow from the software sprite.
The visible Wine probe in `windows/tests/examples/cursor_capture.rs` exercises
`SetCapture` without clipping, loading pauses and hide/show bursts. Its native
sprite and completion log must be checked separately from the game backbuffer.

## Raw pointers across the boundary need stable backing

Commands carry `u64` param fields the unix side dereferences (`setVertexBytes` ptrs, `commands_ptr` inside `PassDescriptor`, the `PassDescriptor` array itself). The backing must not move while the receiver can read it. A synchronous handler finishes its borrows before `unix_call` returns. An asynchronous handoff must retain its backing until an explicit consumption acknowledgement; storage the GPU still reads remains retained until GPU retirement. Returning from an enqueue call alone does not release either obligation.

A growing `Vec<u8>` silently reallocates on capacity growth, invalidating every previously-returned pointer; the unix side then dereferences freed memory, Wine's SEH shim translates SIGSEGV to `STATUS_ACCESS_VIOLATION` (`0xc0000005`), and the PE side sees `unix_call` return non-zero. Prefer `Vec<Box<[u8]>>` (one heap block per allocation) or a chunked bump allocator where chunks never move. `FrameEncoder.scratch` is the canonical example.

## `status=0xc0000005` from `unix_call` is a unix-side SIGSEGV

Wine's unix-call dispatcher wraps each handler in a SEH-translation shim. Any `0xc0000005` means the unix side crashed mid-call — the PE side's own early-return error logs (`queue retain failed`, `renderCommandEncoderWithDescriptor returned nil`, …) will **not** fire. Diagnose by instrumenting each step of the unix-side path with a log line keyed to what it's doing; the last line printed before the PE-side error is the crash site.

## Shared wire values are typed in `unix/shared`

Every symbolic wire value has one typed definition in `mtld3d-shared`. Metal enum codes, masks and stage selectors live in `mtl.rs`; frame-operation tags and transport controls belong beside their protocol definitions. Use fixed-representation enums or `bitflags!` fields rather than locally restated integers. Keep D3D9 ABI constants in `mtld3d-types`.

**Never** restate the encoding as a local `const`. **Never** write an integer literal at a call site or decode arm.

The three cdylibs are separate linkage units, but they are bundled and trust
one another. They share a private ABI for matching builds. Do not design the
frame command stream as a general transport with mixed-version compatibility,
field serialization or deserialization, or a defensive whole-frame validation
pass. Public D3D input validation remains at the API boundary.

PE constructs the final canonical command records directly. Unix reads those
same immutable records. Each record has an explicit fixed-width layout,
alignment and initialized padding, with size and field-offset assertions on all
PE and Unix targets. Variable data uses aligned inline arrays or retained
spans. Command tags select the corresponding record type; they do not require
reconstructing an owned Rust operation. Keep derived command semantics and dirty
suppression unchanged unless a separate change justifies altering them.

The producer contract still requires initialized values, stable backing and
correct ownership. Matching binaries do not establish those lifetime rules.
Retain actual synchronization, query generations, reset ordering, admission and
failure handling. Test and assert construction and layout invariants without
adding generic diagnostic inventories to ordinary frames. An internal contract
failure poisons the affected runtime and preserves storage until cleanup; it
must not cause a dangling reference or a wait that can never complete.

API recording cost is the primary performance constraint. A native improvement
does not justify slower API calls. Do not add per-command allocations, extra
payload copies, frame serialization at `Present`, or waits to simplify the
native consumer. Keep PE cancellation owners local and native runtime owners
native. Include a handoff field only when its actual consumer needs it.

How to apply:
- New thunk field with symbolic meaning → its shared protocol type. Sizes/offsets/counts/`!= 0` booleans → `u32`.
- Adding a value: extend its shared protocol definition and any conversion helpers. The compiler points at every exhaustive consumer match.
- Bit-flag fields use `bitflags!` (`TextureUsage`, `ColorWriteMask`).
- `Command::param_a/b/c/d` carry polymorphic `u32`s whose meaning depends on `Command::cmd`. Stay `u32` on the struct; encode via `Enum::Variant as u32` in the `Command::foo` constructor and decode via `Enum::from_repr(raw)` (strum `FromRepr`) in the dispatcher — never a bare `match raw { 0 => …, 1 => …, … }`.

A `BlitCommand::CopyTextureToTexture` carries its copy depth in `depth`,
starting at z=0 at both ends. Zero keeps the original one-slice form for 2D
and cube commands; volume preservation supplies the addressed mip's full
depth. The unix side bounds-checks that depth against both live textures'
mip dimensions before encoding the copy. Array slices remain separate in
`src_slice` and `dst_slice`.

## The drawable is the layer's size, and present owns the resample

`CAMetalLayer.drawableSize` is kept at the layer's own `bounds × contentsScale`, never at the guest's back-buffer size. `layer::sync_drawable_size` pushes it at attach and again on the presenter before every direct `nextDrawable`; for a clocked frame the presenter only measures it (`layer::drawable_sizes`, getters only) and the show thread writes it before its own `nextDrawable` (`layer::apply_drawable_size`), because `setDrawableSize:` with a new size waits while another thread is inside `nextDrawable` on the same layer. It is pushed at all because the documented default is captured once and does not follow the layer: a freshly created wine metal view reports a real `bounds` beside a `0x0` `drawableSize`, and a window resize moves `bounds` without moving `drawableSize`. The one layer whose `drawableSize` is not its own geometry is a parked one, shrunk to drop its pool while no device presents through it and restored at the next attach.

That is what makes the composite pass a 1:1 copy. A drawable that is not the size of the layer's backing store gets rescaled by the compositor, on top of whatever present already did, and the phase of that second resample is not ours to control: a ratio near 1.0 shows up as the whole frame, interface included, sitting a pixel off where it was drawn. Re-syncing per present rather than per `Reset` is what covers the frames between a window resize and the guest reacting to it.

The one exception is a scaled ("looks like") display mode, whose backing store has more pixels than the panel: the display scales every composited frame down to the panel anyway, so present would write pixels nobody sees. There the drawable is the layer's share of the panel, `bounds × contentsScale` scaled per axis by panel over backing (`mtld3d_shared::render_size::panel_drawable_size`), which puts a layer covering the screen exactly on the panel's pixels. A back buffer larger than the panel rasterizes at the same share (`render.panelFit`, `panel_fit` in `windows/core/src/render_scale.rs`, rounded through the same `scale_rounded`), sized against the panel and backing the attach reports for the window's screen (`AttachMetalLayerParams::panel_width` and its three siblings), so its frame fits the cap and present is a 1:1 copy. The unix side also publishes those sizes into a word the device owns (`screen_sizes_ptr`, packed by `ScreenSizes`), at attach and from the main-thread display-follow pass whenever the window's screen changes, the same backing contract as `backing_scale_ptr`; the device reads the word whenever it sizes the back buffer again (an auto-resize, a `Reset`), so a window moved to another screen is sized against that screen. The main-thread refresh publishes the panel and the screen's frame on the attachment record (`follow_screen_pixels`): the panel as the largest pixel size among the display's modes flagged native, looked up again only when the window's display changes or the displays are reconfigured, and the frame in points, which the presenter takes to the layer's pixels at the `contentsScale` it reads for the layer's own size, so a retina-mode change moves both at once. The cap applies only when the frame being presented fits it in both axes, so a game rendering at the backing store's size keeps its 1:1 copy, and it never enlarges, so an exact 2x mode, a layer at scale 1 and an external display at its native mode are left alone. A capped drawable keeps the panel's aspect, which differs from the layer's by a fraction of a percent, so the layer's `contentsGravity` is resize rather than aspect-fit, and the compositor stretches it over the layer; uncapped, gravity is inert. The same refresh sets the layer's magnification filter: linear while the backing store is scaled down to the panel, where a capped drawable is magnified back, and nearest otherwise, as winemac creates the layer, so a layer at scale 1 on a 2x screen is doubled pixel for pixel. The presenter logs the cap once when it starts and once when it stops.

So every back-buffer-to-drawable difference is resolved by the presenter's present buffer, by exactly one of two routes (`present_route` in `command.rs`): `MTLFXSpatialScaler` when the drawable is larger in both axes and the GPU has MetalFX, and the present shader for everything else, a bit-exact copy at matching extents and a filtered stretch otherwise. Only the shader covers any ratio, so it is also the backstop when a scaler declines.

The layer is `framebufferOnly`, so no blit and no scaler writes the drawable: every route ends in a render pass. Nothing needs to read it either, since every guest read of the frame goes to a persistent back-buffer or front-buffer texture. A framebuffer-only drawable stays compressible and eligible for direct-to-display, where one that is not keeps an EDR layer in the compositor. `MTLFXSpatialScaler` writes a Private intermediate of the drawable's extent and format, and a nearest-texel copy pass (`encode_exact_copy`) carries it onto the drawable. A frame no pass could encode presents a cleared drawable, logged once.

A framebuffer-only layer can still be composited while anything under it in the window paints, as seen on an M1 Max (an M5 Max goes direct with the same layers in place, in a window covering the screen or with an untimed present). Two of winemac's layers paint there: the window frame view's layer carries the window's background colour, which `AppKit` puts there because Wine's content view is not opaque, and the content view's layer holds Wine's window surface image as its `contents`, set again on every surface flush. The main-thread refresh that follows the display at the first present, every 32 presents after it and on a display change (`clear_covered_window_layers`, called from `refresh_attachment_on_main` in `macdrv.rs`) clears both while the metal view is shown and both its bounds and its visible rectangle cover the content view, to within a sixty-fourth of a point (Wine's frames come from integer Win32 rectangles, so the comparison is exact up to float noise and no visible strip passes); the opaque game layer then hides the surface image completely, so no pixel of it shows. The bounds are needed because the visible rectangle can reach past them, since views do not clip to their bounds: in a titled Wine window a metal view with 1600x900 bounds reported a 1600x932 visible rectangle, the frame view's size. The metal view fills the content view, so a window whose content view it covers loses both. A titled window loses its background colour too, though its title bar strip lies outside the view; whether keeping it would let an untimed present go direct on an M1 Max was not measured. A view that leaves part of the content view uncovered clears neither, and so does a hidden metal view: Wine hides the client view when another client surface takes over, and some Wines on every surface flush, and the surface image is then all the window shows. The refresh restores nothing: Wine sets the image again on its next flush and the colour on the window's next show, and whenever `AppKit` or Wine sets either property again, the next refresh clears it again while the cover holds. The one restore is the park's: a view a departed device leaves is hidden, and the park marks the window's content view for display, so Wine's `updateLayer` puts the surface image back at once rather than leaving the window empty until its next flush.

A fullscreen mode of another aspect than the screen is letterboxed: under `EmulateModeset` the Cocoa window covers the screen, the client view sits at the letterbox rect, and winemac paints the black bars as a layer of the content view, below the client views. A metal view at the client view's bounds leaves those bars beside the game's layer, and the window is composited. So the Wine host frames the metal view at the content view's bounds while it stays a subview of the client view (`letterbox_frame.rs` under `macdrv/wine/`; the picture's placement in the drawable is `metal/letterbox.rs`): winemac keeps a client view shown across its window surface flushes, and builds the overlay that shows child windows above it, only while that client view holds a metal view (`is_d3dmetal_client_view_presenting`), so the view does not move to the content view. Only the toplevel's client view, or a child window's client view that fills it, gets the frame: a device on any other child window keeps its client view's bounds, since covering the screen would cover the toplevel's drawing and its other children. The frame reaches past the client view's bounds because views do not clip their subviews by default; a client view, or a view between it and the content view, that clips keeps the metal view at the client view's bounds, logged once. The drawable then covers the screen, the attachment record carries the bars as shares of each axis, and every present route draws the frame into the rect between them through a viewport and clears the rest to opaque black (`PresentTarget`); `MetalFX` scales to that rect's extent. The fit runs at attach, in the main-thread refresh, and on every frame change of the metal view, its client view or the content view, so a mode change and a return to a window are followed, and a view that no longer letterboxes goes back to its client view's bounds.

How a present is timed decides direct-to-display as well. On an M5 Max with macOS 27.2, a present the system times to the display (`presentDrawable:afterMinimumDuration:` with any non-zero duration, `displaySyncEnabled`, `presentDrawable:atTime:`) is composited in any window that does not cover its screen, titled or borderless, and goes direct only when the window covers the screen; an untimed `presentDrawable` went direct in a titled window and in a borderless one, neither covering the screen. The Metal HUD's Direct or Composited label was the measurement. So a game with vsync on in a window is composited, and that is kept: pacing on our side with an untimed present would give up the display-timed cadence that carries variable refresh on a ProMotion panel (the present's minimum duration, under [Threading model](#threading-model)).

## Adding new thunks

1. Add variant to `Thunks` enum in `mtld3d-shared` `lib.rs` (count and iteration via strum).
2. Add param struct in `mtld3d-shared` `params.rs` (`#[repr(C, align(8))]`). Field types have fixed width and explicit representation. Symbolic values use the corresponding shared protocol enum or flags. Assert size, alignment and offsets on every PE and Unix target. Rust-owned collections, references and callbacks are not wire fields. `impl Thunk` with the matching code.
3. Add handler in `mtld3d-unix`, add arm to `dispatch()` (exhaustive match = compile error if forgotten).
4. Call via `unix_call(&mut params)` from `d3d9`.

## Label every Metal object created

Every `MTLDevice.new*…`, `MTLCommandQueue.commandBuffer()`, `MTLCommandBuffer.{render,blit}CommandEncoder*`, and per-stage descriptor that produces a Metal-side state object must get a `setLabel:` call before it's handed back across the boundary or used. Strings start with `mtld3d-` followed by the role and an identifying suffix — `mtld3d-tex-{tex_id:#x}`, `mtld3d-vbib-{buffer_id:#x}`, `mtld3d-frame-{submit_seq:#x}`, `mtld3d-pass-{idx}`, `mtld3d-samp-{key:#x}`, `mtld3d-backbuffer`, `mtld3d-depth`, `mtld3d-readback`, `mtld3d-mipgen`, …

A shader library and its function carry the label of their body, `mtld3d-vs-{hash:032x}` or `mtld3d-ps-{hash:032x}`, with `air-` before the hash of an AIR body (`BodyId::label`), since every function is named `mtld3d_vs` or `mtld3d_ps` and one library serves every key of its body. A render pipeline's label is its two function labels joined by ` + `, followed by ` no-color` for a pipeline without a colour output and ` mrt=…` for extra colour targets.

Xcode GPU frame captures, Metal validation logs, and the Metal HUD display these labels everywhere they show a Metal object. Without them every handle shows up as `Buffer (8KB)` / `RenderCommandEncoder` / `Texture (BGRA8 1024×1024)`, which makes any handle-recycle / cross-device-alias / contention investigation start with "and which one is this?". With them the mapping back to a mtld3d-side identity (`TextureId` / `BufferId` / `submit_seq` / pass index / packed-bits state key) is one column in the resource browser.

How to apply:
- Resource creation descriptions carry the appropriate identity (`TextureId`, `BufferId`, `SamplerKey` or `DepthStencilKey`). Native helpers compose the label from that identity and set it at creation. Requests that still cross PE/Unix encode the identity as a fixed-width field; Unix-only state descriptions use native Rust fields.
- For *per-frame* objects created entirely on the unix side (the per-frame `MTLCommandBuffer`, per-pass `MTLRenderCommandEncoder`, blit encoders, mipgen + readback transients), label inline at the create site using whatever in-scope identity disambiguates instances (`SubmitDescription::submit_seq`, the `pass_idx` loop variable, a static role string).
- For *descriptor-then-state* paths (`MTLRenderPipelineDescriptor`, `MTLSamplerDescriptor`, `MTLDepthStencilDescriptor`), call `setLabel` on the **descriptor** before the `newXxxStateWithDescriptor:` call — the label propagates onto the resulting state object.

Trait-import caveat: `setLabel` lives on different traits depending on the object. `MTLBuffer` / `MTLTexture` / `MTLSamplerState` / `MTLDepthStencilState` need `use objc2_metal::MTLResource;`. `MTLRenderCommandEncoder` / `MTLBlitCommandEncoder` need `use objc2_metal::MTLCommandEncoder;`. `MTLCommandBuffer` and `MTLCommandQueue` provide it on their own protocol traits, no extra import.

Cost: one `format!` + one `NSString::from_str` + one objc dispatch per create call. Negligible — paid only at object-create time (cache miss / per-frame at most). Ship unconditionally; never gate on `cfg(debug_assertions)`.

## Logging

Every crate logs via `log` + `env_logger`. All targets sit under `mtld3d::*` and `env_logger` matches by `::`-separated prefix, so `RUST_LOG=mtld3d=warn` is the single switch for the whole project; unset, everything logs at `info`. Levels: `info!` for one-shot milestones, `warn!` for unimplemented stubs and fallback paths, `error!` for unexpected internal failures, `trace!` for per-call breadcrumbs, `debug!` for routine per-call noise useful in deep debugging.

| Target                    | Scope                                                                    |
|---------------------------|--------------------------------------------------------------------------|
| `mtld3d::d3d9`            | `windows/d3d9/` + `windows/core/` (everything except `dxso` and `perf`)  |
| `mtld3d::d3d9::cursor`    | hardware cursor (HCURSOR) lifecycle, bitmap cache, wndproc               |
| `mtld3d::d3d9::display`   | fullscreen transitions and mode-sets (info), mode enumeration (trace)    |
| `mtld3d::d3d9::passes`    | pass-break and pass-open probes, per-pass and per-RT shape rows (trace)  |
| `mtld3d::d3d9::state`     | every RS/TSS/SAMP write the game makes (trace)                           |
| `mtld3d::d3d9::cascade`   | shadow-map cascade summary per frame, caster writes vs samples (trace)   |
| `mtld3d::d3d9::depth`     | depth-stencil binds, per-stage depth-sampler mask, load actions (trace)  |
| `mtld3d::d3d9::tex`       | texture create, lock/unlock dirty flags, bind-time mip flush (trace)     |
| `mtld3d::d3d9::blit`      | accepted `StretchRect` blits, including the scaling render path (trace)  |
| `mtld3d::d3d9::draw`      | per-draw breadcrumb (trace)                                              |
| `mtld3d::d3d9::sampler`   | sampler-state translation (trace)                                        |
| `mtld3d::d3d9::caster`    | one row per unique shadow-caster pipeline state (trace)                  |
| `mtld3d::d3d9::decal`     | the depth bias applied per (VS, PS) pair and depth state (trace)         |
| `mtld3d::d3d9::mem_watch` | address-space watch: threshold warnings (warn), breakdown (debug)        |
| `mtld3d::dxso`            | Shader emitters (`trace` dumps MSL, and names AIR without its bytes)     |
| `mtld3d::perf`            | 2-second averaged performance summary (`PERF=1` builds only)             |
| `mtld3d::shim`            | Wine unix-call PE shim DLL                                               |
| `mtld3d::unix`            | Metal-side `.so`                                                         |
| `mtld3d::unix::command`   | command-buffer completion/error and backbuffer allocation/view records (debug) |
| `mtld3d::unix::cursor`    | software cursor: input routes, blockers, uploads, submissions and completion    |
| `mtld3d::unix::present`   | presented-cadence probe, one row per frame (trace)                       |
| `mtld3d::unix::depth`     | comparison-sampler creation, the unix mirror of `d3d9::depth` (trace)    |
| `mtld3d::unix::visibility` | occlusion queries: a frame that fills a visibility buffer continuing in another, one row per full buffer (debug) |

Each cdylib initializes the logger independently and idempotently; `mtld3d.so` has no owning entry point, so `d3d9.dll` dispatches a one-shot `InitLogger` thunk from its init path. Every line goes to the process's log file, `<exe>-<pid>.log` under `mtld3d-logs` beside the executable (`log.dir` moves it), never to the standard streams: a game a launcher spawned has no usable ones. `<pid>` is the macOS process id, so a launch never overwrites the log of the one before it; the directory keeps the ten newest logs and the ten newest traces of each executable name, counting only the names `mtld3d_shared::log_paths` gives (`<exe>-<pid>.log` and `<exe>-<pid>-<n>.gputrace`), so another executable's files and other programs' files in a shared directory stay, and the file appears with the first line written, so a process that logs nothing leaves nothing behind. A process can crash before its first `Direct3DCreate9` names the location, so `InitLogger` already carries the default one, `mtld3d-logs` beside the executable as the PE side derives it at load. A crash here is a terminal fault: one in `mtld3d.so`, an abort, a foreign fault on a thread Wine cannot serve, an exception code that is always fatal, or a panic. Its report, from the unix signal handler or from the PE side, opens `<exe>-<pid>.log` there while the location is still pending, with the unix side's backlog ahead of it: every line `mtld3d.so` logged so far and every d3d9.dll line already forwarded. The d3d9.dll lines still queued for a logging thread that has not started (before `Direct3DCreate9`, every line since `DllMain`) go ahead of it only for a panic, whose hook forwards them first; a report from the exception handler, an always-fatal code, goes without them. A panic's report opens with the account std's default hook prints to stderr, `thread '<name>' (<id>) panicked at <file>:<line>:<column>:` and the message on the next line, behind a `[mtld3d::d3d9] PANIC: ` prefix and ahead of the crumb trail: the hook writes it synchronously, from a fixed buffer, with the thread's name read from its Win32 description rather than from std, since under `panic = "abort"` nothing runs after the hooks and the default hook's copy reaches only stderr (`mtld3d_core::crash_report::PanicLine`). Without a default location the report and those lines go to stderr. The signal handler does this with `mkdir(2)`, `open(2)` and `write(2)` alone, on a path built when the location was named, only tries the sink's lock, and leaves `errno` as it found it (`log_file::crash_fd`). A first-chance fault, which the game or Wine may still recover (a protection probe, a guard page, a handled access violation), opens nothing: its report goes to stderr from the signal handler and into the backlog from the PE side, so a process that lives on keeps its log where `log.dir` puts it, or has none if it never creates a device. A game-code fault that Wine then finds unhandled keeps only its first-chance stderr line, the PC labelled `memory=guest` when it lies in the guest's address space: Wine ends such a process with `TerminateProcess` on itself, with or without a debugger, which ends in `_exit(2)` and runs nothing of ours, and the PE line in the backlog dies with it. A fault in another module is reported once per address, so a probe that repeats does not use up the reports. The first 64 addresses that fault on allocated or reserved memory get a report, and so do the first 64 of all other faults: a game that loads its files through handled access violations faults on its own memory from many addresses, which leaves room for the crash on a null pointer, or on one to freed address space. A crash at an address with an earlier handled fault of the same kind, or past those 64, has no line. The report leaves the thread's last error as it was, since the program may handle the fault and read it. Behind a `fault outside d3d9.dll` line, and behind the `FATAL` line of the first 8 addresses, a `fault context` line carries the access and its target, the code bytes at the pc (`not-executable` or `unreadable` in their place when the pc is not in memory that holds code, so no data is logged), the registers, and under `stack=` the code addresses among the top 1024 words of the stack as module and offset (the name from the module's own export directory, `exe` for the program, the base for a module that names itself nowhere), so the instruction and its callers can be read without the game's file. Every byte it reads is checked with `VirtualQuery` first, and no other content of the stack is written. A top-level unhandled-exception filter would see the exception while the process is still alive, but it is not installed: the startup code MSVC links into every executable it builds (Visual Studio 2015 and later, `__scrt_set_unhandled_exception_filter`) replaces such a filter after a statically imported d3d9.dll's `DllMain` without chaining to it, and a filter left behind by a `FreeLibrary` before any device would point into unmapped code unless the image were pinned from load.

The Unix initialization also records CoreFoundation's loaded path, Mach-O
header address and UUID at `info` level under `mtld3d::unix`. It resolves the
address of the linked `kCFRunLoopCommonModes` export without reading a CF
object. This identifies the framework actually mapped in that process,
including an image in the dyld shared cache. Missing path or UUID information
is explicit. The record uses the same startup backlog and process log as the
build stamp; the allocating loader query never runs from a signal handler.

### Reset and fullscreen transitions

A resolution change or an alt-tab is diagnosable from a log at the default level. Each `Reset` that reaches validation (a null argument and an encoder that has already failed return before it) writes one line on `mtld3d::d3d9`, naming the old and new back-buffer size, the format, the buffer count, windowed or fullscreen with the refresh rate, the swap effect, the presentation interval, the auto depth-stencil format and the outcome, with the reason for a rejection (`mtld3d_core::reset_summary`). A success logs at info when it changed something the device presents with (a resize, a windowed/fullscreen switch, a new fullscreen mode or refresh rate, or any other present parameter, a presentation interval alone included) or when it recovered a device that was waiting for a `Reset`; otherwise it logs at debug, which covers games that call `Reset` on every step of a window drag after the device already followed the client area. A rejection or failure logs at warn the first time and at debug while the device keeps waiting for a successful `Reset`, since games retry a failing one every frame. With illustrative figures:

```
IDirect3DDevice9::Reset 1728x1117 -> 1280x720 X8R8G8B8, 1 back buffer, fullscreen at 60 Hz, swap effect DISCARD, interval ONE, auto depth-stencil D24S8: ok, back buffer recreated
```

An extended device's line names `IDirect3DDevice9Ex` and the method called, `Reset` or `ResetEx`. Its outcome says what an extended `Reset` does: the state and default-pool resources kept, which back buffer or depth surface the application held and got detached, and the targets rebound to the swap chain. A failure ends with what it left: a rejection leaves the device unchanged, and a failed rebuild keeps the state but needs another `Reset`. A rejected extended `Reset` owes nothing, so the device marks its first warning instead of waiting for a `Reset`, keeps the retries at debug, and logs the next success at info as ending the run of failures:

```
IDirect3DDevice9Ex::ResetEx 1280x720 -> 1920x1080 X8R8G8B8, 1 back buffer, windowed, swap effect FLIPEX, interval ONE, auto depth-stencil D24S8: ok, state and default-pool resources kept, back buffer recreated, the held back buffer detached, targets rebound to the swap chain
```

`mtld3d::d3d9::display` writes one info line for each fullscreen transition: entering fullscreen, staying fullscreen across a `Reset`, leaving it (with the reason: a windowed `Reset`, the device's release or a failed `CreateDevice`; a windowed `Reset` that asks for the client area leaves provisionally and logs a second line if it puts fullscreen back), the app losing focus (`WM_ACTIVATEAPP` with FALSE, which puts the registry display mode back) and regaining it (the mode set again and the monitor re-covered). Each line names the display mode requested and what user32 did with it, or the registry mode restored, and the window rect the window was given, or that the window was in place already and nothing was written to it. An extended device's leave keeps the window at its fullscreen rect and gives it back the visibility it had before fullscreen, and its line says that instead of a rect. An external resize of a fullscreen window that the device answers by re-covering the monitor logs the incoming size, the monitor rect, the session's display mode and the session's re-assert count; the re-asserts are bounded by the guard's budget between refills, and after 16 in one session the rest log at debug. When the guard gives up, its one warning carries the same figures. A covered window, which needs no answer, logs at debug. Before the device writes the window's styles and rect, on entering, across a `Reset` or on activation, a line names the window's thread and the writing one, since the writes wait for the former. The writes of leaving fullscreen, of answering an external resize and of activating the focus window have no such line. While the device is fullscreen it also names the monitor's rect to Wine as the one the window presents to (`set_present_rect` in `platform/win32/fullscreen.rs`), so a window the game itself moves off the screen stays shown until the device covers the monitor again; an app that loses focus under a mode smaller than the desktop gives that rect up with the mode. A Wine that refuses the rect is named once at info. A `Reset` that enters, keeps or leaves fullscreen also logs its start and its return on `mtld3d::d3d9`, with the calling thread and the window's; a windowed one, and the retries of a failing one, log both at debug. None of these lines repeat per frame.

### The address-space watch

A 32-bit build of `d3d9.dll` walks its address space with `VirtualQuery` every 600 presents (`windows/d3d9/src/device/mem_watch.rs`). The walk, both threshold latches, the region map, the process-wide holder figures, the formatting and the logging run on the device's watch thread ("Threading model" above), so `Present` pays a counter bump and one atomic load, and one non-blocking send per sample. The device's own figures, the live textures' footprint, the upload leases, the texture upload-snapshot arena and the frame arenas, are computed by the next `Present` after the thread asks for them, which it does only for a sample that logs, so a line lands a present or two after its walk. The thread waits two seconds for that answer at most, so a game that stops presenting (a loading stall, the run-up to running out of space) still gets its warnings: the threshold warnings and the region map are logged without the device's figures, with a clause saying no present answered within 2 s of the walk and naming the figures left out (textures, mip data, texture staging, upload leases, texture snapshots, frame arenas), followed by the page boxes the thread reads itself (the total, surfaces, vertex/index backing, encoder leases, open locks, pool parked, deferred frees) with no `other`, and the debug breakdown of that sample is dropped with a debug note. Each answer echoes the index of the sample it answers, and the thread throws away one that answers a request it gave up on. The free figure is the sum of the free regions the walk visits, each trimmed to the 64 KiB allocation granularity (a reservation can only start on a granule boundary, so a sliver smaller than a granule counts nothing), next to the largest of them, so the largest block never exceeds it. It is not `GlobalMemoryStatusEx`'s `ullAvailVirtual`: Wine computes that as the total minus the process working set, and on macOS the working set is the resident size of the whole process, the 64-bit host side included, so it falls with resident growth while the 32-bit space stays free. The crash lines carry the same two figures as `free_mib` and `largest_free_mib`: each `FATAL` line, and the first four `fault outside d3d9.dll` lines of either kind, since each takes a walk. A 64-bit build starts no watch thread and skips the walk and the thresholds, since its space cannot run out and Wine takes 9 to 19 ms to walk it, and keeps the breakdown below, logged from `Present`.

Two latches watch the samples, one on the free total (1536, 1024, 768, 512, 256 and 128 MiB) and one on the largest free block (512, 256 and 128 MiB), so a fragmented space with plenty free in total still warns before a large allocation fails. A sample below a threshold it had not crossed before logs one warning per latch naming the lowest threshold crossed, with the page-box breakdown below, and then one `address space map:` line: region counts by owner (image, mapped file, private commit, private reserve) and the largest used regions and holes. Each threshold is reported once per process. The first sample only arms the latches: a process already below some thresholds then, such as one without large-address-aware and its 2 GiB, logs one info line saying so and reports only the lower ones. The warnings log at warn on `mtld3d::d3d9::mem_watch`, so they show by default.

`RUST_LOG=mtld3d::d3d9::mem_watch=debug` adds a line every second sample (about ten seconds), without the rest of the layer's debug output. With illustrative figures:

```
address space: 1836 MiB free, largest free block 1182 MiB, walked 2310 regions in 1730 us; mtld3d holds 4998 textures with 715 MiB of mip data; page boxes 1042 MiB: texture staging 640, surfaces 24, vertex/index backing 3, encoder leases 2, open locks 0, upload leases 240, texture snapshots 1, pool parked 126, deferred frees 0, other 7; d3d9.dll heap 1110 MiB committed, peak 1140; outside page boxes 68: frame arenas 4, the rest 64; page boxes peak 1080; texture staging split default static 300 / render target 220 / default dynamic 70 / other 50, 295 MiB before page rounding; vertex/index backing split writeonly static 0 / dynamic 3 / other 0; locks on static default textures 0
```

The walk's region count and duration, in microseconds of the PE side's calibrated counter, say what the sample costs the watch thread in that process. Every page-box figure is padded bytes on the PE side, the 16 KiB multiples `PageBox` allocates in the 32-bit space or a packed buffer backing's length with its slack, so the named holders and `other` add up to the total (`mtld3d_core::address_space::PageBoxHolders`). Texture staging is what the device's live textures hold, every level not yet dropped and every cube face level, split by pool and usage: default-pool static textures, default-pool render-target textures (whose 2D levels hold staging only once a CPU path has used them, and whose cube faces always do), default-pool dynamic textures, and every other pool; "before page rounding" is the same staging at the lengths the levels asked for, and the gap between the two is the rounding a chain of small levels costs. Surfaces are the backing of system-memory and scratch offscreen plain surfaces, the staging of lockable render targets and the page a back-buffer `LockRect` or `GetDC` holds; encoder leases are the renamed vertex/index backings and upload snapshots the PE side keeps until the encoder acknowledges its last read; open locks are the vertex/index backings a rename replaced while an earlier `Lock` of the buffer was open, which its pointer still addresses until the last `Unlock` hands them to retention, and the backings of `Staged` buffers released while locked (all three `mtld3d_core::held_pages`). Vertex/index backing is the CPU copy of live buffers, split by the class that decides whether it can be released (`mtld3d_core::buffer_backing`). Upload leases are texture staging the texture itself let go of and only the device's upload leases still keep, because native code holds an owner of the pages (the upload's read, the encoder's cached wrapper of the level) whose acknowledgment has not arrived; the sample walks the device's retained leases and counts an allocation only when every reference to it is a lease's (`mtld3d_core::guest_pages::LeaseOnlyPages`), so staging a texture still holds stays under texture staging. Texture snapshots are the chunks of the device's texture upload-snapshot arena ("CPU writes over a queued upload" above), read or not, at most 16 MiB: copies of the boxes partial texture uploads carry, apart from the vertex/index upload snapshots counted under encoder leases. Pool parked is what the recycle pool keeps for reuse. Deferred frees are the staging boxes of released textures that wait for a later `Present` to free them. `other` is everything else: read-back pages of a call in progress, the room of shared index pages that no live buffer fills (free slots, the rest of a slot behind its buffer, slots the GPU may still read), and any holder not counted yet. Pages the native encoder allocates for itself (padded repack staging, depth read-backs, evicted visibility buffers) live outside the 32-bit space and are in none of these figures. The heap figure is what `d3d9.dll`'s snmalloc has committed and handed to its allocators, and the most it has had committed at once, two atomic loads: the page boxes, every other heap block of the image, and what its per-thread caches keep for reuse. The part above the page-box total is split once more: the frame arenas are the chunks of the device's `ScratchArena`s (the open frame's, the packets in flight and the two storages kept for the next frames), each kept at the ordinary chunks its largest frame grew it to, and the rest is every other block plus what the allocator keeps after a free. Page boxes peak is the most bytes live page boxes have held in that heap at once (`mtld3d_core::page_box::peak_bytes`). The packed buffer backings are page boxes too, but lie in a heap of their own (`platform/win32/packed_heap.rs`), so the `d3d9.dll` heap's figures and the page boxes' peak leave them out. A heap that stays at its peak after the page boxes fell from theirs is memory the allocator kept after the page-box peak, not blocks something still holds (`mtld3d_core::address_space::HeapFigures`): snmalloc keeps freed boxes' pages committed in its per-thread caches whenever their 2 MiB block still holds a live allocation, hands them to the next allocations, and does not release the address space it reserved while the image is loaded, so the heap's peak stays within the page boxes' peak, plus the heap outside the page boxes on the last breakdown logged before the page boxes reached their peak (the page boxes' peak, not the heap's; the first breakdown when none was logged before it), plus 32 MiB, and the address space that peak took does not come back (`windows/tests/tests/e2e/reset_heap.rs`). The heap outside the page boxes is read on that line and not at load because the image's other blocks grow with what the game loads: Left 4 Dead's are 7 MiB at its menu and 26 to 35 MiB with a map loaded, before any `Reset`. A heap that peaks above that bound holds something that neither the retained page boxes nor the heap outside them on that line explain. The threshold warnings carry the same holder clause and heap clause; one whose device figures did not arrive leaves the part outside the page boxes unsplit.

### Command-buffer completion and encoder errors

`RUST_LOG=mtld3d=warn,mtld3d::unix::command=debug` enables
`EncoderExecutionStatus` collection for frame, upload, synchronous readback and
creation-time texture-clear command buffers. These buffers keep retained
resource references in both modes; with the target disabled, creation uses
the ordinary `commandBuffer()` path.
Collection can add CPU, GPU and memory overhead, and logging every completion
can be verbose. Use a bounded workload when gathering diagnostics.

The frame/upload callbacks, retirement waits, CPU submission cleanup,
readback wait and diagnostic-only initialization callback log `command-buffer`
records with the actual buffer, queue and device addresses, device registry
ID and name, labels, role, sequence where known, observation site,
numeric/named status and error options. Roles come from
the constructor-owned labels; an unrecognized or missing label reports `unknown`.
Readback and initialization sequences are `unavailable`. Initialization uses
the exact `mtld3d-init-clear` label and `initialization-callback` observation
site. One buffer can appear at several sites, so correlate the addresses and
site with the sequence and log order. Addresses can be reused after release,
and log order is not a causal order across queues.
No new wait is added. The initialization callback adds scheduling and logging
work only with diagnostics enabled, so captures can alter failure frequency.
Only a recorded `Completed` status establishes successful completion of that
observed buffer; absence of an error record does not.

On failure, the following `command-buffer-error` record names the same buffer,
sequence and site and includes the signed `NSError` code, domain and description.
It checks the encoder-info array and each element's protocol conformance before
printing labels, numeric/named states and signposts in recorded order. Variable
strings are quoted and escaped to keep each record on one line. Missing errors,
missing keys, malformed payloads, empty arrays and unavailable protocol metadata
remain distinct. Encoder labels and signpost arrays are read through Foundation's
nullable key-value getter after checking `NSObject` inheritance. Nil metadata is
reported as `missing`, an empty signpost array as `empty`, and wrong value or
element classes as malformed. A conforming encoder outside `NSObject` retains
its state with object metadata reported as `unavailable-non-nsobject`.
No per-draw signposts are inserted, so existing labels can be all the driver has.
`Unknown`, `Completed`, `Affected`, `Pending` and `Faulted` remain distinct:
`Affected` does not establish that the encoder caused the error, and an encoder's
`Completed` state does not make the whole buffer successful.

The initialization callback captures no resource, PE memory or caller borrow.
Its executable lifetime depends on the D3D loading contract: `CreateDevice`
pins `d3d9.dll` before a clear can be submitted, so no `FreeLibrary` unloads
it, or its statically imported shim and Unix image, while the process lives,
and the detach at process exit self-terminates. Native unit clients compile
this code into their test executable. This is not a general contract for a
client that directly loads and unloads the shim or Unix image. Process exit
can end callbacks before they log; the shutdown fence does not prove all
earlier callbacks finished, and missing records remain unobserved
completions.

The target also records each successful backbuffer's base and optional view
and MSAA handles with its request device and queue. Each refused sRGB view
records the live base texture and device identities, actual base label,
dimensions, format, usage, type, mip and array sizes, and requested view
format, type, ranges and swizzle. Extra view queries run only in the enabled
refusal branch. The ordinary allocation errors carry the live allocation
device and registry ID; backbuffer failures carry the request device and
queue handles. Join these records within the process and creation interval:
addresses can be reused, and system driver errors without texture handles
cannot be matched one-to-one by timing alone. A refused optional view does
not establish a failed base allocation or memory exhaustion.

Cursor-overlay buffers and the empty teardown fence are outside this
target's construction and observation scope. A clean local run validates
construction and completion on that device; it does not demonstrate a real
error payload or establish another GPU's fault attribution.

The same debug target records synchronous encoding metadata. `render-pass`
reads the assembled descriptor just before render-encoder creation: four color
slots, depth and stencil, their actual texture and resolve bindings, subresources,
load/store/clear values and resolve filters. `commands` counts the existing
command list, including state setters; it is not a draw count. `texture-copy`
records accepted texture-to-texture endpoints, slices and validated region.
`readback-copy` records the final selected source after any readback resolve or
fallback, the actual destination Metal buffer, PE destination address/length,
and encoded offset, row pitch and image pitch. Image pitch counts block rows
for compressed textures. Its `site` is `readback-blit` for a copy on a command
buffer of its own, which the existing `readback-wait` record completes, and
`queued-readback` for a `GetRenderTargetData` or `GetFrontBufferData` copy in a
frame's ordered blit stream, which completes with its frame.
Texture extents in these records are base-level extents; `level` selects the mip.

The depth transfer behind RESZ is one of those copies. It records its two ends
as a `texture-copy` at site `depth-transfer/0`, before any of its encoders
exist: the live source and destination textures, their levels, their sample
counts and the destination region. It reaches the destination through private
depth and stencil planes rather than one `copyFromTexture:`, so that record
states the transfer it was asked for, not the operands of a single encoded
copy. When the sample-zero compute pass runs, a `depth-transfer-resample`
record follows at site `depth-transfer/1` with `sample=0`, naming the private
multisample copy the kernel samples and its stencil view, or the planes
extracted from a single-sample source, the output planes the destination copy
then inserts, the source and output regions, the kernel's four row strides
(depth in floats, stencil in bytes) and the dispatch grid and threadgroup. A
transfer whose source is already single-sampled at the destination's size needs
no compute pass and emits no such record, so its `texture-copy` stands alone.

These records include command-buffer pointer, label and queue, plus pass or
blit site, so a producer attachment can be followed through copies into a
readback destination. All additional property queries and formatting are behind
the debug filter. They establish encoding inputs, not pixel correctness or
successful encoder creation. The attachment count is fixed, but label lengths
and the number of passes and copies determine output volume. Measure lines and
bytes on the focused test before enabling this target for a full-suite capture.
Join within a process and ordered resource lifetime: pointers and per-device
sequences can be reused, and successful full-suite logs lack direct test identity.
No pixel contents are read by these records.

For a bounded manual CI run, set `e2e_filter` to
`msaa::depth_test_holds_on_a_multisampled_target` and `e2e_log` to
`mtld3d=warn,mtld3d::unix::command=debug` in the workflow dispatch form. The
existing e2e steps pass `e2e_log` as `RUST_LOG` and retain their process logs in
the e2e artifacts. An empty input preserves the ordinary logging default.

### Ctrl+Shift+P: three-frame dump and GPU capture

Pressing Ctrl+Shift+P in a game records the next three frames twice over. The hotkey is a letter chord because no Ctrl+Shift function-key chord is free: a bare F12 is Steam's default screenshot key, the Metal HUD's menu takes Shift+F8 to Shift+F12 and Ctrl+Shift+F9 to Ctrl+Shift+F12, and macOS takes its Ctrl+F1 to Ctrl+F8 keyboard-navigation shortcuts even with Shift held, all before Wine sees the key. P is a letter key at the same place on the common layouts (QWERTY, QWERTZ and AZERTY), so its virtual-key code does not move with the layout. A press is P going down while Control and Shift are held and Alt is not, sampled once per `Present` with `GetKeyState`, so a game that leaves its key or mouse button messages unread loses it: Wine stops updating a thread's key state while one waits in its queue. On a Mac keyboard that is the Control key, not Command: Wine's Mac driver reports either Command key as Alt (`VK_LMENU`, `VK_RMENU`) and maps Option to no key by default, so holding Command blocks the chord. Holding the chord fires once, and pressing Control and Shift after P is already down does not fire (`windows/core/src/capture_chord.rs`). The log gets one `[dump]` line at info level for every D3D9 event of those frames that a GPU trace cannot show: render-target, depth-stencil, viewport and scissor changes, clears, surface copies, occlusion query traffic, and every draw with the states that decide its pass shape, its shaders and its textures. At the same time a Metal GPU trace of the same frames lands beside the log file as `<exe>-<pid>-<n>.gputrace`, numbered per press; the process needs `MTL_CAPTURE_ENABLED=1` in its environment for that half, otherwise the log says so and the dump still runs. The two sides name each other: each `frame end` line carries the label of the frame's command buffer, and every dumped draw sits in a `draw N` debug group in the trace, so `gpudebug`'s `find` or Xcode's search lands on it directly.

Set `MTL_CAPTURE_ENABLED=1` for a capture session only, never in a launcher's environment for every run: Metal then loads its capture layer at launch, and the layer sits under every Metal call whether or not a capture is running. On `make bench` with `PROD=1 PERF=1` it raised the submit thread's pass replay in `wow_112_busy_frame` from 0.94 ms a frame to 2.75 to 4.03 ms (three runs each, alternated), and turned `wow_335a_busy_frame` submit-bound, its `frame.p50` 22 to 25 % higher. The log says which a process had: the first device's creation logs `metal tools: capture layer loaded` or `not loaded`, with the values of `MTL_CAPTURE_ENABLED` and `MTL_HUD_ENABLED`, a `PERF=1` build warns once when the layer is loaded, and every perf window carries `metal_capture_layer_count`. Do not start the Metal HUD's Generate Performance Report while `MTL_CAPTURE_ENABLED` or `MTL_DEBUG_LAYER` is 1: either variable then wraps the `MTLDevice`, and the report then crashes the process (an Apple bug, #1083).

### The Main Thread Checker

AppKit's views, windows and screens belong to the main thread, and the layer touches them from the API, encoder, submit and presenter threads only through `run_on_main_thread_sync` or the main-queue dispatches of the cursor overlay. A call that slips past that rule does not fail where it is made: it corrupts state AppKit keeps on the main thread and the process dies later, inside an autorelease pool pop in Wine's own code, with no frame of the layer on the stack. A checked `MainThreadMarker` catches the class methods that take one; it cannot catch an instance method on a view or window the code already holds, such as `-[NSView window]`, nor anything the Wine driver does.

`debug.mainThreadChecker = true` loads Apple's Main Thread Checker (`/usr/lib/libMainThreadChecker.dylib`, which lives in the dyld shared cache) from the `OpenLog` thunk, the first thunk that runs with the configuration resolved and, since `mtld3d.so` links AppKit, after the framework is in the process; inserted at launch through `DYLD_INSERT_LIBRARIES` it reports nothing under Wine. Loaded, it swizzles every AppKit method that requires the main thread and writes `Main Thread Checker: UI API called on a background thread: -[NSView window]` plus a `Thread name:` line to stderr for a call from any other thread. `make test` sets the key in `MTLD3D_CONF_TEST_COMMON`, the configuration every leg shares, and exports Apple's `MTC_CRASH_ON_REPORT=1`, under which the checker ends the process at the report, on the offending thread, so the e2e runner charges the death to the test that made the call and keeps the process's stderr with the report in it. The key is for the suite: a game runs without the checker and without the swizzle. The suite's windows stay hidden, so a present there skips `nextDrawable` and the checker never sees what that call reaches; the present-path tests therefore run in workload children of their own under `debug.presentOccluded` and count, from the present target's debug lines, the drawables they acquired, so they cannot pass without running that call.

### The Metal HUD rows

On macOS 27 and later, a game run with `MTL_HUD_ENABLED=1` shows a section of its own in Metal's performance HUD, under the State Reporters caption, which the HUD fixes for every reporter outside Apple's own: a header row with `mtld3d` and the release identity, the same `v0.11.0-73-g5b164ca` string the log's first line carries, and the device's live figures below it. The first attached layer reports the identity through `SRStateReporter` as the label of the domain `mtld3d` (`unix/unix/src/hud_state.rs`), and every game layer names that domain in its `developerHUDProperties` under `MTL_HUD_STATE_REPORTER_DOMAINS`, which is what puts the rows on screen without the HUD's configuration panel. The layer keeps whatever HUD properties it already had and never sets `mode`, so the rows appear only where the HUD already does, and a value of `MTL_HUD_STATE_REPORTER_DOMAINS` in the environment is carried into the layer's list (`ALL` or `*` is left as it is) rather than replaced. Domains compare case-sensitively, so a list that names the domain the layer used before, `MTLD3D`, no longer shows anything of it and gains `mtld3d` like any other list. The configuration panel, opened from the HUD's menu-bar menu or by triple-clicking the overlay, hides the rows for the rest of the run. `StateReporting` is opened at runtime; on macOS 26 the log carries `hud state: the Metal HUD rows require macOS 27` once and nothing else changes. On macOS 27 it carries `hud state: reported <identity> under mtld3d`, `hud state: the game layer's HUD shows the mtld3d row (…)` and, once the HUD has loaded, `hud state: the HUD is loaded, reporting live rows under mtld3d`, once each.

The figures are volatile metadata, one row per key, which the HUD indents by two spaces and sorts by key with `compare:`. The keys and values are built in `mtld3d_core::hud_stats`:

| Row | What it counts | Scope and refresh | Source |
| --- | --- | --- | --- |
| `Frame draws UP` | Draws from user-pointer data (`DrawPrimitiveUP`, `DrawIndexedPrimitiveUP`) in the last presented frame | The device; each sample | The encoder's replay of each draw record, by its vertex kind; every record counts, including a draw `emit_draw` then leaves out, such as one whose build is pending or failed |
| `Frame draws VB` | Draws from vertex buffers in the last presented frame | The device; each sample | The same count |
| `Frame passes` | Metal render passes the last presented frame submitted, its mid-frame flushes included | The device; each sample | `finalize_submit`, per submission |
| `Live textures` | Textures alive on the device | The device; each sample | The encoder's texture cache length |
| `Mem 32-bit largest MiB` | The largest free block of a 32-bit address space, the limit for the next large allocation; left out in a 64-bit process and before the first walk, and 0 after a walk that found less than 1 MiB | The process; every 600 presents (`SAMPLE_EVERY`), not at the HUD's sample rate | The holder device's address-space watch, its last walk |
| `Mem guest pages MiB` | Page boxes `d3d9.dll` has in use in the game's address space (texture staging, surfaces, vertex and index buffer copies, leases; with a host source for `Lock` memory the upload copies it counts are not in that address space), not counting the reuse pool, so this row and `Mem reuse pool MiB` add up to what it holds, to within 1 MiB, since each rounds down to whole MiB | The process; each sample | `d3d9.dll`'s live page-box counter less its pool gauge; the two are read one after the other, not as one snapshot, so a pool read above the live total shows 0 |
| `Mem in flight MiB` | Vertex and index buffer copies held until the GPU has finished with them. A buffer released with its CPU copy counts its length until then, although the copy is free at once unless the GPU reads it in place or it was still locked, so the figure can exceed the address space these copies take | The device; each sample | The retained-bytes counter the API thread's retention cap reads |
| `Mem reuse pool MiB` | Page boxes `d3d9.dll` keeps parked for reuse, in every lane of the pool | The process; each sample | `d3d9.dll`'s recycle pool gauge |
| `Shaders FF` | Distinct fixed-function shader keys the game's draws used since the device was created, one per vertex and pixel shader key, failed builds included. These are keys the encoder built from the game's draw state, not D3D objects: a key comes only from a game draw whose stage has no shader bound, or, for the vertex stage, from a pre-transformed (`XYZRHW`, `POSITIONT`) draw, including one with a pixel shader bound. Releasing a shader removes nothing, and the count only grows until the device is destroyed, with one exception: fixed-function vertex keys whose build failed leave the count when the encoder's reset cleanup runs (a `Reset` that changes the implicit surfaces or the device window, or an automatic back-buffer resize), so each gets one more build, until a draw that uses one records it again. A pixel key keeps its place through that cleanup. The layer's own passes use libraries of their own and do not count | The device; each sample | The source-keyed library indexes |
| `Shaders programmable` | Distinct shader programs the game created since the device was created, both stages and every model, not the live shader objects. The encoder keys each program by its bytecode's content hash (`ProgramId`), so the same bytecode created twice counts once, and keeps it for the device's life: releasing a shader does not remove it, and only the device's teardown clears the cache, not `Reset` | The device; each sample | The encoder's program cache length |

With several devices the holder's rows mix scopes: the frame counts, the textures, the in-flight bytes and both shader counts are the holder device's, while the guest pages, the reuse pool and the largest free block belong to the process and read the same whichever device holds the rows. The two process-wide counters are statics of `d3d9.dll`'s copy of `mtld3d-core`; the unix side has its own copy, so the PE side passes their addresses once in `CreateEncoderParams` (`guest_page_bytes_ptr`, `guest_pool_bytes_ptr`), and since a static lives as long as the image, the encoder may read them for as long as it runs. Both are `u64` so their layout does not depend on the PE pointer width.

The HUD draws a metadata value only when it is a number or a date: it formats a value through `stringValue`, which a string does not have, and leaves the row out. So every value is an integer, and the unit is part of the key. The rows obey five rules, each held by a test in `hud_stats/tests.rs`. Every key, with the widest value it can carry (ten digits for a count or a MiB figure, four for the address-space row, which never exceeds the 4096 MiB of a 32-bit space), fits in 33 columns with the two-space indent and a free column before the value, the width of the default panel; the HUD centre-truncates a row wider than its panel. The keys are ASCII, start with their group word (`Frame`, `Live`, `Mem`, `Shaders`, in that order), and sort the same way by bytes and ignoring case. The release identity is at most 26 characters, so it fits beside `mtld3d`; a longer development identity gives up hash digits. A row appears only once it carries information and never disappears afterwards, so the panel does not jump as a figure falls back to 0: each reporter keeps a `HudRowLatch` that hides a row until its first nonzero sampled value on that device and shows it from then on, at 0 too. The latch sees only the samples described below: at most two a second, the frame counts from the last presented frame, and only while that device's encoder holds the rows. A game that never draws from user-pointer data or never creates a shader of its own shows no `Frame draws UP` or `Shaders programmable` row. The address-space row is left out until the watch has walked, which a 64-bit process never does, and latches on its first walk whatever it found, since a walk that found less than 1 MiB shows 0 and that is the state the row exists to show. The latch lives as long as the encoder, so a `Reset` keeps it, and an encoder that takes the rows over from another device starts from its own latch, empty if it has never held them.

The encoder samples on its own thread, after it has sent a frame's reply, at most twice a second by its calibrated clock, and only once the HUD has loaded: neither Metal nor Core Animation links `libMTLHud`, which carries the HUD's reporter manager, so that class appearing is taken as the HUD appearing. A sample reads figures that are kept anyway and walks nothing; the API thread pays nothing, and the per-draw cost is two integer adds on the encoder. The watch thread of a 32-bit build stores its walk's largest free block in an atomic the device shares with the encoder (`largest_free_word_ptr` in `CreateEncoderParams`), as the MiB figure plus one, so that zero means only that no walk has happened yet and a walk that found less than 1 MiB free still shows its row, at 0. The domain is one per process, so with several devices the figures of the newest one that renders are shown: an encoder takes the rows at its first sample, which follows its first encoded frame, so a device that never submits a frame takes nothing; it reports only while it holds them, and the holder's teardown clears them while it still holds them, after which the next surviving encoder to sample takes them over. The holder records the clock reading of each of its samples in a second process-wide word, and an encoder that samples while the holder has not for two sample periods (a second) takes the rows, so a device that submitted once and went idle does not keep the rendering device's figures off the HUD. The two words change without a lock: a takeover that races the holder's own sample can make both report once, and the rows settle on one encoder at the next sample.

## Perf infrastructure

The `mtld3d::perf` summary in `windows/core/src/perf.rs` is compiled in only on a `PERF=1` build (`cfg(perf_tracking)`) and emits a multi-line report every 2 s at `info!` under `RUST_LOG=mtld3d::perf=info`. Counters group by which thread owns them (API, encoder, submit, presenter); subtimers indent under their parent. The `Submit thread` block reports `Encode+commit` (the thunk's execute less the wait) and `Present wait`, the wait for the previous present to commit; the `Present thread` block reports `Drawable wait`, still the `gpu_wait` bucket, and `Snapshots`, an event count of the presents that went out from a copy of the back buffer: none in steady state, one per read-back; `Slot waits` counts the copies that first waited for a slot, a wait on the display and the tripwire for the ring's size, 0 being the goal. Both blocks come back with the next payload, lagged one frame. What a returning submission folds back, its timings, its snapshot and its GPU time, carries over to the next sample rather than being reset at the next frame's start, and two submissions folded into one sample add up (the presenter hands each drawable wait to the first present-bearing submission after the present it timed, so no wait is counted twice), so a blocking flush that drains the previous async present before its own frame begins still reports that present's submission. Banner shows `bottleneck=…` based on `present_block` share + `gpu_wait` vs `enc_cpu`; the four terminal buckets are echoed on a `buckets:` line for auditability. The same Info gate also enables the per-call cycle accounting: one switch. Pass / workload shape (per-pass dump, `present_texture=…` audit line, per-RT pair stats) lives on the separate `mtld3d::d3d9::passes=trace` switch; those are diagnostics, not perf metrics.

The per-call and per-draw timers run in one frame in 16 on average (`FRAME_SAMPLE_PERIOD` in `perf.rs`); in the others none of them reads the clock, and an API timer only counts its call. A timer costs about as much as a cheap call, 12 to 17 ns as measured under Rosetta and not re-measured on the arm64 Wine, so a `PERF=1` build that timed every call of every frame ran its API thread about half again slower than the production build it stands for, and `bench-ab`, which only runs `PERF=1` builds, judged API and encoder changes partly by timer cost. The API thread draws the gap to the next timed frame, at random so a workload that cycles through a few frame shapes is not timed on one of them only, when a presenting drain closes a frame; a mid-frame flush sends a piece of the frame out under the same flag. The frame's counters carry the flag to the encoder, whose per-draw phase and detail timers follow it. A timed frame times exactly what every frame timed before: every API timer, the draw snapshot phases, the `keys` sections on their own one draw in 16, `Wait for GPU`, and the encoder's phase and detail timers, with the same nesting and exclusive time. What still reads the clock in every frame is once a frame or rare: the `Frame` calls (`Present` drains the frame part way through and its time lands in the next frame), `Send stall`, the drain's frame time, the encoder's op loop, finalize, decode and submit-stall timers, the submit thread's and presenter's timings, and the compile workers. The summary keeps two windows. The timer rows, the time rows built on them and their per-call ratios come from the timed frames and divide by their count (`timed=` in the grid's header, `timed_frames=` on the `perf-kv` line); counts, gauges, faults and the compilation rows come from every frame and divide by every frame (`frames=`), so a rare event in an untimed frame still shows, and so do the peaks of the timers that read the clock in every frame. Nothing is scaled. The benchmarks read `api.p50` and `frame.p50` from every frame, so the untimed frames show production cost there, while the slower timed frames reach the frame-time tails. A benchmark's two-second window holds a few hundred timed frames; a game at 60 frames a second about eight, so its timer rows move more from one window to the next than they did. The gaps come from a generator of their own, apart from the one that picks the timed `keys` draws, seeded from the time-stamp counter when the device is created, so the frames a device times depend only on that seed and its frame count, and two runs of one benchmark time different frames: a timer row's sampling error differs from round to round and averages out over the rounds of a comparison, which matters on a benchmark whose frames each run one kind of call (`api_call_cost`).

`Encode+commit` splits into three children the unix side times with `NanosSetTimer` inside `SubmitFrame`: the frame-leading blits, the replay of every pass descriptor (upload and draw, each pass's own blits included), and the frame buffer's completion-handler install plus both commits. A `resid` row takes what is left (command-buffer creation, the present settle less its wait, the upload buffer's handler, submission bookkeeping), so the children add up to their parent. The `GPU` block reports `GPUEndTime - GPUStartTime` per command-buffer role (frame, upload, present) as ms per frame, with the number of buffers behind each and no peak, since a report does not line up with one frame. It is not the device's whole GPU time: snapshot copies, read-backs, creation-time clears, the cursor overlay and the shutdown fence are not counted, nor a frame or upload buffer submitted before its sequence or counters were wired. A synchronous submit behind a barrier is timed and folded like an async one and adds to what the barrier drained, so `Encode+commit` and its children always describe the same submissions. Each completion handler adds its buffer's time to the device record, and the next `SubmitFrame` of that device moves the sums into its `SubmitTimings` output and leaves zero behind, so every buffer is reported once, one submission after it finished. Buffers of one queue can overlap on the GPU, so the roles add up to busy time, not wall time, which the block's label says. All of it travels as nanoseconds in the native `SubmissionOutcome.timings` result; outside a `PERF=1` build, or with the perf target off, the handlers read no time and every field stays zero.

The API frame telemetry payload uses a separate duration contract: its
durations are elapsed ticks of the source runtime's clock, not nanoseconds or
absolute timestamps. Each device owns a source-clock calibration mailbox. A
background worker publishes its immutable `u64` frequency through an
`AtomicU32` state (`Pending`, `Ready`, or `Failed`), with release/acquire
ordering. The PE owner retains this mailbox while the native runtime can read
it, joins its calibration worker before native destruction, and releases it
only after native readers stop. The native runtime also owns its local
calibration worker. Neither side assumes a frequency or subtracts timestamps
from different clocks.

Calibration runs on background workers, so neither the API nor encoder intake
waits for it. The encoder thread retains up to 4096 frame samples while either
frequency is pending. Once both frequencies are ready, deferred aggregation on
the encoder thread rescales source durations into native duration ticks using
the two published frequencies, preserves queued samples, and uses the existing
nanosecond and millisecond report conversions. Calibration failure or exceeding
the pending bound logs `perf-invalid:` and stops accepting further samples while
retaining pending samples and counting rejected samples. Rendering continues;
this does not report device loss. Teardown joins both calibration workers before
the final deferred drain. This contract adds no runtime setting and applies only
to `PERF=1` telemetry.

Each report identifies its owning encoder thread with `encoder=ThreadId(...)`,
which distinguishes D3D device instances without a shared counter. The interval
header gives its first and last device reset epochs. Inverse outcomes and
upload event counts are interval totals, not cumulative counters. A span
containing several epochs includes work before and after Reset. Reset flushes the old frame before advancing the API epoch.

The `inverse-view` rows partition consumed vertex draw uniform builds into
`bypass` (no active clip planes), `hit` (all sixteen view matrix bit patterns
match), and `recompute` (including the existing singular identity fallback).
Clean snapshots and dirty snapshots that do not rebuild this uniform contribute
nothing. `builds = bypass + hit + recompute`; `enabled-hit` divides `hit` by
`hit + recompute`, and is `n/a` for zero enabled builds. Each reset epoch has its
own row within a reporting interval, so reuse across frames is counted but
reuse across a cache reset is not implied. Counts saturate at `u64::MAX`; an
overflow of a count, total, or epoch sets `saturated=true` and makes the rate
`n/a`. Avoided inverse attempts relative to the original unconditional builder
are `bypass + hit`, not the number of draws or a frame-time gain.

This instrumentation adds an outcome store and a saturating counter increment
with an existing short API-state borrow per consumed build. Epoch aggregation
runs per frame; reporting formats once per interval. It adds no per-build timer,
allocation, atomic, or second matrix comparison. All fields and callsites
compile out without `PERF=1`. Use normal builds for timing comparisons.

Counter aggregation — mixing these up misreads the log:

- **Time counters** (anything ending in `ms`): per-frame averages.
- **Event counters** (passes, commands, draws, calls, fresh, discards, wraps, …): raw window totals; divide by `frames=N` for a rate. Never average an event counter: that silently rounds rare signals to zero. The `perf-kv` line below follows the same rule: every count is a `_total`.
- **Depth counters** (retention depth, retention KB): f64 averages, formatted `.1`.
- **Cache-size snapshots**: point-in-time at window emit, neither averaged nor summed.
- **Peak counters** (`peak …` cells): max value on any single frame in the window. The per-call and per-draw timers run in the timed frames only (see the frame sampling above), so their peaks are the worst timed frame; the timers that read the clock in every frame (`Frame`, `Send stall` and `other` under it, the API thread's frame, the encoder's `Closures (op)`, `Finalize` and `Submit stall`, the submit and present threads) take theirs from every frame.

No ANSI colour anywhere: every line goes to the process's log file, and `env_logger` is told so (`WriteStyle::Never`) rather than left to auto-detect a terminal, which under Wine would be wrong in both directions.

### The `perf-kv` line

The grid is for a reader; a tool comparing two builds reads the line logged
right after it, at `info!` on the same `mtld3d::perf` target, once per window:

```text
perf-kv v1 window_s=2.004 frames=312 timed_frames=20 frame_ms=6.412 frame_peak_ms=9.870 ...
```

It is one line of space-separated `key=value` pairs after the `perf-kv v1`
tag, never styled, rendered by `render_kv` and `CompilationPerf::append_kv`
from the same window and the same derived sums the grid reads, so the two never
disagree. `window_s` (seconds), `frames` (every frame of the window) and
`timed_frames` (the frames that ran their timers) always come first; after them the
order is fixed but a parser should not rely on it. Keys are `[a-z0-9_]+`.
Values are plain decimal numbers with a `.` point, no units and no separators:
floats carry three decimals, integers none. The suffix names the unit and how
the value aggregates:

| Suffix | Value |
| --- | --- |
| `_ms` | Milliseconds per frame: a timer row's total over `timed_frames`, a compilation row's (and the two `comp_async` waits') over `frames`, except the two compilation remainders (`comp_resolve_remainder_ms`, `comp_pipeline_remainder_ms`), which are computed from the encoder's per-draw phases and so divide by `timed_frames`. |
| `_avg_ms` | Milliseconds per occurrence of the event the key names, the window's total over its count; 0 with none. |
| `_peak_ms` | Milliseconds on the window's worst single frame for that timer (for `comp_*` rows, its worst submission; for `comp_async_latency`, its longest install). |
| `_total` | The window total of a count: calls, draws, passes, uploads, renames, builds, faults. Never averaged, per the rule above; a consumer divides by `frames` for a rate. |
| `_bytes` | A size gauge: the window's peak, or a sample at the summary where the key's row says so. |
| `_count` | A count gauge: the window's peak where the key says `peak`, otherwise sampled at the summary (the cache sizes), or a flag latched at encoder start (`metal_capture_layer_count`). |

Compatibility: keys are only ever added. A key whose meaning, unit or
aggregation changes gets a new name and the old one goes away rather than
changing under a tool that compares builds across it. The `v1` tag changes only
when the line's own format does (the separators, the value syntax, the header).
A consumer ignores keys it does not know and treats a missing key as not
measured. Eight keys can be missing: `vbib_gpu_copy_total` is left out when one
of its inputs saturated, where the grid prints `saturated`;
`faults_minor_total` and `faults_major_total` are left out of a window that
sampled no faults (the first window, which has no baseline, or one closed
before a sample arrived), where the grid prints 0; and the five memory
gauges, `process_footprint_bytes`, `unix_heap_bytes`, `malloc_in_use_bytes`,
`metal_allocated_bytes` and `tex_staging_wrapped_bytes`, are left out of a
window closed before their sample arrived, where the grid prints `n/a`.

Every key, with the grid row it mirrors. A `<x>` stands for each name listed
in its row, and every family carries the suffixes its row names.

| Keys | Meaning |
| --- | --- |
| `frame_ms`, `frame_peak_ms` | `Frame total`, the API thread's frame. |
| `api_d3d9_ms`, `api_outside_ms`, `enc_work_ms`, `submit_work_ms`, `gpu_wait_ms`, each with `_peak_ms` | The `buckets:` line: D3D9 calls less the present stall, game code (`Outside d3d9`), encoder CPU less its submit stall, `Encode+commit`, and `Drawable wait`. |
| `api_calls_ms`, `api_calls_peak_ms`, `api_calls_total` | `D3D9 calls`: its time (present stall included) and its calls. |
| `api_<x>_ms`, `_peak_ms`, `api_<x>_calls_total` | The category rows: `device`, `vertex_buffer`, `index_buffer`, `texture`, `surface`, `query`, `state_block`, `vertex_decl`, `vertex_shader`, `pixel_shader`. |
| `query_wait_ms`, `_peak_ms` | `Wait for GPU` under `Query`. |
| `dev_<x>_ms`, `_peak_ms`, `dev_<x>_calls_total` | The `Device` sub-buckets: `frame`, `draws`, `render_state`, `tex_stage_state`, `sampler_state`, `shader_const`, `bind`, `state_block`, `misc`. |
| `present_stall_ms`, `dev_frame_other_ms`, each with `_peak_ms` | `Send stall` and `other` under `Frame`. `Present` drains the frame part way through, so in a timed frame `present_stall_ms` and `frame_ms` include the stall of the `Present` before it, usually an untimed frame's. |
| `latency_wait_ms`, `latency_wait_peak_ms`, `latency_waits_total` | `GPU behind` under `Frame`: the time `Present` waited for the frame-latency bound, measured in every frame, and the presents that waited. Like the send stall it belongs to the frame after the `Present` that waited, and `other` and `api_d3d9_ms` leave it out. |
| `frames_in_flight_total`, `frames_in_flight_peak_count` | Presented frames whose draw work had not completed when `Present` handed one over, that one included, counted over the last 64 presents before any wait. The total over the window's frames is the mean (`perf.frames_in_flight_pf` in a benchmark's metrics), the peak count the deepest; a pipeline nothing bounds reads 64. |
| `draw_snapshot_ms`, `draw_snapshot_<x>_ms`, `draw_push_op_ms`, each with `_peak_ms` | `snapshot` and its parts under `Draws` (`stages`, `c_ff`, `c_pr`, `keys`, `bumps`, `resid`), and `push_op`. |
| `draw_snapshot_keys_<x>_ms`, `draw_snapshot_keys_resid_ms`, each with `_peak_ms` | The parts of `keys`: `vdecl`, `rs`, `rt_ds`, `variant`, `vs_source`, `ps_source`, and `resid` (the grid's `rest`). A section timer costs about as much as a small rebuild, so the sections are timed on one rebuilding draw in 16 of the timed frames, picked by a per-device xorshift: one rebuilding draw in 256 overall. On those draws each section is timed inside its dirty branch and the whole `keys` scope is timed again into a slot of its own; `resid` is that sampled `keys` less the sampled sections, so it holds the reads between the sections plus the part of the section timers' cost outside their own intervals. All seven are scaled by the rebuilding draws over the sampled ones, so they add up to the sampled `keys` scaled up, which typically exceeds `draw_snapshot_keys_ms` (taken on every draw) by about what the section timers would cost if every rebuilding draw were timed; it is an estimate, so a quiet window can read below. Each section's figure includes part of its own timer's cost. The `_peak_ms` of these seven are estimates: one frame's sampled draws scaled by that frame's ratio, noisy and biased high as a window maximum. |
| `draw_snapshot_rebuild_draws_total`, `draw_snapshot_sampled_draws_total`, `draw_snapshot_rebuild_<x>_total`, `draw_snapshot_sampled_rebuild_<y>_total` | `Snapshot rebuilds`: the draws that rebuilt any section, the ones among them whose sections were timed, per section the draws that rebuilt it (`<x>`: `rs`, `stages`, `rt_ds`, `vdecl`, `variant`, `vs_source`, `ps_source`, `vs_const`, `ps_const`, `alpha_ref`, `fog_color`, `bump_env`, `vs_const_i`, `vs_draw`, `vs_const_b`, `ps_const_i`, `ps_const_b`), and for the six timed sections (`<y>`) the sampled draws that rebuilt it. Divided by `dev_draws_calls_total` a rebuild count is a rebuild rate. A timed section's cost per rebuild is its sampled cycles over its sampled rebuilds; the counts on this line cover every frame while the sections are timed in the timed frames only, so the quotient is the grid's `ns/rebuild` column rather than a figure this line yields. |
| `bind_<x>_ms`, `_peak_ms`, `bind_<x>_calls_total` | The `Bind` sub-buckets: `texture`, `buffer`, `shader`, `rt_ds`, `ff_fixed`, `view_scissor`. |
| `surf_<x>_ms`, `_peak_ms`, `surf_<x>_calls_total` | The `Surface` sub-buckets: `lock_rect`, `unlock_rect`, `get_dc`, `release_dc`, `misc`. |
| `enc_ms`, `enc_op_ms`, `enc_finalize_ms`, `enc_submit_stall_ms`, each with `_peak_ms` | `Encoder thread`, `Closures (op)`, `Finalize`, `Submit stall`. |
| `enc_op_<x>_ms`, `_peak_ms` | The op phases: `resolve`, `pipeline`, `state`, `probe`, `samplers`, `binds`, `tex_raw`, `stage_up`, `const_rng`, and `resid`. |
| `enc_op_resolve_<x>_ms`, `enc_op_binds_<y>_ms`, each with `_peak_ms` | The nested phases: `consts`, `skip`, `lookup`, `resid` under `resolve`; `cbind`, `vbib`, `draw`, `resid` under `binds`. |
| `submit_ms`, `submit_<x>_ms`, `present_wait_ms`, each with `_peak_ms` | `Submit thread` (present wait included), its `Encode+commit` children (`blits`, `passes`, `commit`, `resid`) and `Present wait`. |
| `snapshots_total`, `slot_waits_total` | `Snapshots` and `Slot waits`. |
| `gpu_ms`, `gpu_<x>_ms`, `gpu_<x>_cbs_total` | `GPU` time in all and per role (`frame`, `upload`, `present`), and the command buffers behind each role. No peak, as in the grid. |
| `vb_rename_total`, `ib_rename_total`, `vb_discard_total`, `ib_discard_total`, `vbib_preserve_cpu_total`, `vbib_rename_bytes_total`, `vbib_in_place_total`, `ib_lock_wait_total` | VB/IB `rename`, its `discards`, `preserve` and `bytes`, `in-place`, and `lock wait`. `in-place` counts the vertex-buffer partial locks written in place under a queued draw; `lock wait` counts the index-buffer locks, plain partial or NOOVERWRITE, that waited for queued draws instead. |
| `vbib_staging_uploads_total` | `staging up`. |
| `vbib_reorder_total`, `vbib_full_skip_total`, `vbib_full_skip_bytes_total`, `vbib_gpu_copy_total`, `vbib_gpu_copy_bytes_total`, `vbib_alloc_fail_total` | `reorder`, `full skip`, `GPU copy`, `allocfail`. |
| `vbib_destroy_total`, `vbib_ret_cap_drain_total`, `vbib_ret_cap_submit_total` | VB/IB `destroys` and `ret cap`. |
| `vbib_retention_peak_count`, `vbib_retained_bytes` | VB/IB `retention`: peak depth and peak bytes. The depth includes what waits for the destroying thread. The bytes include the length of each buffer released with its CPU copy until the GPU has finished with it, although the copy is free at once unless the GPU reads it in place or it was still locked, so they are not a figure of address space. |
| `vbib_pool_hit_total`, `vbib_pool_miss_total`, `pagebox_pool_recycled_total`, `pagebox_pool_recycled_bytes_total`, `pagebox_pool_parked_bytes` | `pool` and `parked` (peak); the recycles and parked bytes are the encoder's own pool's. |
| `tex_rename_total`, `tex_discard_total`, `tex_preserve_cpu_total`, `tex_in_place_total`, `tex_reorder_total`, `tex_destroy_total` | Texture `rename`, `discards`, `preserve`, `in-place`, `reorder`, `destroys`. `in-place` counts partial locks written in place over an upload of the frame being recorded that no GPU operation has seen. |
| `tex_snapshot_total`, `tex_snapshot_bytes_total`, `tex_snapshot_full_total`, `tex_snapshot_declined_total` | Texture `snapshot`: partial uploads that copied their box into the upload-snapshot arena, the bytes copied, the snapshots the arena had no room for (`full`), and the uploads of marked levels whose box it cannot take (`declined`: off the compressed block grid, or over a chunk). Both of the last two read the staging. |
| `tex_snapshot_waits_total`, `tex_snapshot_wait_ms`, `tex_snapshot_wait_recording_total` | Texture `snapshot` `waits`: a full arena's waits for its oldest chunk's uploads to retire and the API-thread time they blocked, and the full arenas whose oldest chunk the frame being recorded reads (`recording`), which read the staging without waiting and are not counted as `full`. |
| `tex_uploads_total`, `tex_uploads_<x>_total` | Texture `uploads` and their paths: `raw`, `padded`, `pass`. |
| `tex_retention_peak_count`, `tex_staging_retained_bytes` | Texture `retention`: peak depth and peak bytes. |
| `tex_wrapper_create_total`, `tex_wrapper_retire_total` | Texture `churn`: staging wrappers created, per level and one per chunk of the texture upload-snapshot arena, and queued for their destroy (at the first upload from a backing, a backing change, a replay after an aborted submission, or the texture's release; a chunk's wrapper lives until shutdown). |
| `tex_staging_wrapped_bytes` | Texture `wrapped`: the padded staging under the encoder's cached per-level `bytesNoCopy` wrappers, sampled at the summary. A cached wrapper keeps its upload lease, and so the guest pages, alive on the PE side. |
| `tex_dirtyrect_calls_total`, `tex_dirtyrect_partial_total` | `dirtyrect` calls and the partial ones. |
| `cache_<x>_count` | `Caches` at the summary: `textures`, `pipelines`, `samplers`, `programs`, `libs` (shader keys with a library), `bodies` (the libraries the encoder's body table holds, collision builds included), `depth_states`. |
| `metal_capture_layer_count` | 1 when Metal's capture layer was loaded as the encoder started (`MTL_CAPTURE_ENABLED=1`), 0 otherwise; the grid adds a line under its header in a window measured with it. The layer sits under every Metal call, so the submit and GPU rows of such a window are not comparable with one without it. |
| `metal_allocated_bytes` | `metal alloc`: the `MTLDevice`'s `currentAllocatedSize`, sampled at the summary. The device is the process's one device, so it counts every Metal allocation of the process, not this layer's alone. |
| `passes_total`, `commands_total`, `draws_total`, `pipeline_memo_hits_total`, `pipeline_memo_calls_total`, `fan_generated_total`, `up_indexed_total`, `up_oversized_total` | `Commands / passes`. |
| `keys_<x>_calls_total`, `keys_<x>_skips_total` | `Keys gating`: `set_texture`, `set_render_state`, `set_tex_stage_state`, `set_fvf`, `set_vertex_decl`, `set_vertex_shader`, `set_pixel_shader`, `set_vs_const`, `set_ps_const`. |
| `inverse_bypass_total`, `inverse_hit_total`, `inverse_recompute_total` | The `inverse-view` rows, summed over the window's reset epochs. |
| `scratch_small_peak_count`, `scratch_oversized_peak_count`, `scratch_bytes` | `scratch`: peak blocks and peak bytes. |
| `cmd_vec_capacity_bytes`, `cmd_vec_realloc_bytes_total` | `cmd_vec`: peak `size` and window `realloc` bytes. |
| `pagebox_alloc_total`, `pagebox_alloc_bytes_total`, `pagebox_free_total`, `pagebox_free_bytes_total`, `pagebox_uncached_total` | `pagebox` and `uncached`. |
| `pe_pagebox_alloc_total`, `pe_pagebox_alloc_bytes_total`, `pe_pagebox_free_total`, `pe_pagebox_free_bytes_total`, `pe_pagebox_uncached_total`, `pe_pagebox_pool_recycled_total`, `pe_pagebox_pool_recycled_bytes_total`, `pe_pagebox_pool_parked_bytes` | `d3d9.dll`'s share of `pagebox`, `uncached`, the pool's `recycled` and `parked` (peak), carried in the frame payload. The grid adds it to the encoder runtime's, which the `pagebox_*` keys hold alone. |
| `faults_minor_total`, `faults_major_total` | `faults`; absent when nothing was sampled. |
| `process_footprint_bytes` | `footprint`: the process's physical footprint (`ri_phys_footprint` of `proc_pid_rusage`, the ledger value `TASK_VM_INFO` reports as `phys_footprint`), sampled at the summary. It is what the Metal HUD shows as app memory and covers the whole process: Wine, the game and both runtimes of this layer. |
| `unix_heap_bytes` | `unix heap`: what `mtld3d.so`'s snmalloc has committed and handed to its allocators, sampled at the summary with two atomic loads, the same figure the address-space watch reports for `d3d9.dll`. It is every Rust allocation of the native runtime, for every device of the process, and what its per-thread caches keep for reuse. What the system frameworks allocate through `malloc`, Metal's libraries and pipeline states among them, is not in it, so a footprint that grows while this stays flat grew in Wine, the translator, the game, the frameworks or the driver. |
| `malloc_in_use_bytes` | `malloc`: the bytes in use in every `malloc` zone of the process (`malloc_zone_statistics` with a null zone), sampled at the summary. It is the whole process's `malloc`, not this layer's: Wine's unix side and every system framework allocate there, and so do the Objective-C and Metal objects the frameworks create for this layer, so most of the host memory of a pipeline or shader library in the encoder's caches lands here rather than in `unix_heap_bytes`. The footprint less this figure is mostly mapped memory: `unix_heap_bytes` (snmalloc maps its own memory rather than calling `malloc`), the translator, Wine's virtual memory (the 32-bit game's address space included) and the driver's IOKit mappings. The read takes each zone's lock in turn on the encoder thread once per window: 10 to 25 microseconds with about 100 MB in use, about 160 microseconds on the first call, as measured on an x86_64 Wine and not re-measured on the arm64 Wine. |
| `comp_<x>_ms`, `_peak_ms`, `comp_<x>_calls_total`, `comp_<x>_failed_total` | The `Compilation` rows: `vs_miss`, `ps_miss`, `emit_vs`, `emit_ps`, `shader_setup`, `metal_library`, `function_lookup`, `shader_cache_persist`, `pso_primary`, `pso_sibling`, `pso_setup`, `pso_build`, `pso_cache_persist`, `depth_state`; and `resolve_remainder`, `pipeline_remainder` with `_ms` and `_peak_ms` only, since they are computed rather than counted. Written in every window, idle or not. |
| `comp_msl_fallback_shaders_total`, `comp_msl_fallback_pipelines_total` | Shader keys and pipelines built from MSL because their AIR was refused; zero under `shader.language = msl` |
| `comp_async_skipped_draws_total`, `comp_async_skipped_draws_library_total`, `comp_async_skipped_draws_pipeline_total`, `comp_async_pending_peak_count`, `comp_async_installs_total`, `comp_async_latency_avg_ms`, `comp_async_latency_peak_ms` | The first `async:` row: skipped draws, then those waiting on a library and those waiting on a pipeline, most builds in flight, installs, and the average and longest enqueue-to-install latency. |
| `comp_async_deferred_draws_total`, `comp_async_urgent_waits_total`, `comp_async_urgent_wait_ms`, `comp_async_stolen_total`, `comp_async_misses_total`, `comp_async_miss_ms` | The second `async:` row: deferred draws, urgent waits and their time, stolen jobs, misses and the encoder time they cost. Unlike that row, which prints the wait as a window total and the miss cost per miss, both `_ms` keys are per-frame averages. |

### Buffer recycle-pool diagnostics

`PERF=1` and `RUST_LOG=mtld3d::perf=info` emit `pagebox-pool cumulative`
lines on the two-second cadence of the performance summary, one per pool, each
ending in the runtime that owns it. `runtime=d3d9` is the process-wide pool in
`d3d9.dll` that the game's VB/IB renames and texture staging recycle through,
logged by each device's API thread; `runtime=encoder` is the encoder's own pool
in `mtld3d.so`, one per device, which parks the encoder's native boxes. These
totals survive device resets. Several devices log the one `d3d9` pool's totals
each, so their reports overlap; do not add them.

The grid reads both runtimes. The `PageBox` counters and the `d3d9.dll` pool
are statics of the binary that links them, so the API thread carries
`d3d9.dll`'s side in the frame payload (`FrameCounters`): the `PageBox`
allocations, frees and uncached allocations since its previous drain, the
VB/IB lane's parks and their bytes, and the bytes parked at the drain. The
window keeps them apart from the encoder's own: the grid's `pagebox`,
`uncached`, pool `recycled` and `parked` rows show the two together, while
the `perf-kv` line keeps the encoder's runtime on the `pagebox_*` keys and
gives `d3d9.dll`'s the `pe_pagebox_*` keys. Every device reads the
process-wide counters against its own baseline, so two devices' rows overlap
there too.

Subtract consecutive lines to isolate a gameplay interval. Acquire attempts are
`hit + empty + oversize + disabled`; the enabled hit rate is
`hit / (hit + empty + oversize)`. Recycle attempts are
`recycle_parked + recycle_cap + recycle_oversize + recycle_disabled`.
`empty` means no retired box of the requested padded size was parked;
`oversize` means the request exceeded the largest pool class. `recycle_cap`
means the byte budget rejected a retired box. The two oversize byte fields give
cumulative requested logical bytes and the largest logical request, respectively.
They do not measure copied bytes.

All counters and their updates disappear without `PERF=1`. They share the pool's
mutex and preserve its allocation, ownership and retirement decisions. In a
performance build, early disabled and oversized outcomes also take that mutex
for accounting. Hit rate alone is not a speed measurement; correlate it with
the existing page-fault, allocation, rename, upload and frame-time rows before
changing pool limits.

### Shader and pipeline attribution

The same PERF summary appends cold-work accounting from
`windows/core/src/perf/compilation.rs`. VS and PS library misses include
emission, native preparation, the Metal library build (a compile of MSL or a
load of AIR), entry-point lookup,
and cache compression/write. Primary and no-color sibling PSO misses include
native descriptor preparation, the Metal PSO build, and recipe
compression/write. These are measured where the build ran, on a compile
worker or on the encoder while it waited, and recorded when the encoder
installs the result, against the submission that installs it. PSO cache persistence has its own nested row. Draw-path
depth-state misses are separate. Cache hits do not count as creation attempts;
a source-index miss that finds an already-prewarmed library is still a hit.
A library or pipeline build that fails is one attempt and one failure: the
source index or the pipeline cache remembers the key, its later draws are
dropped on the probe. A Reset that goes through the encoder's reset cleanup,
one that recreates the implicit surfaces, forgets the failures so each key
gets one more attempt; a Reset that keeps the back-buffer dimensions skips
that cycle and forgets nothing. A failed no-color sibling drops no draw; its
passes keep their color attachment.

Rows report total duration, ms/frame, peak summed duration on one encoder
submission, attempts (`calls`), and failures. Successful calls are attempts
minus failures. Nested rows overlap their parent totals and must not be added
to them. Resolve and pipeline remainders subtract measured children on each
submission before taking a window maximum. They include cache lookup,
bookkeeping, thunk overhead, and telemetry overhead; they are not a separate
Metal compilation phase. The row `MSL after a refusal of AIR` counts the shader
keys and the pipelines built from MSL under `shader.language = air` and is
absent when there are none.

Each two-second window retains at most five individual operations taking at
least 2 ms. Parent totals do not compete with their children for these slots.
Owned metadata is captured only for a retained operation and formatted with
the summary: device, encoder submission sequence, shader disk identities, and
for PSOs the vertex declaration/layout, attachments, sample count, blend/write
state, and sibling flag. `encoder_ops_same_submission` belongs to that same
submission. It does not correlate the operation with an unrelated API or
presentation peak. A build a worker ran did not occupy the encoder, so its
duration does not come out of the resolve and pipeline phases, and the two
remainders read low while builds are asynchronous.

Two `async:` rows follow the table. The first counts the draws left out of
their frame, split by what they waited on (`library`, a shader library, or
`pipeline`, the pipeline of built libraries), the most builds queued or
running at once, the installs, and their enqueue-to-install latency, average
and longest. The second counts the draws encoded with a placeholder pipeline,
the encoder's waits for builds a draw could not skip (a submission's wait for
its placeholders is one wait, however many draws it covers), their summed
time and the jobs it built itself while waiting, and the encoder's own time
per miss (the probe, the key and the enqueue).

Outside PERF, each device logs one info line once its build counters have
held still for a second:

```text
shaders:   42 compiled in   12ms (FF:   4 VS   8 PS, SM1:   0 VS   0 PS, SM2:  10 VS  20 PS, SM3:   0 VS   0 PS,    9 pipelines in  310ms, 6 shaders shared a library,   745 shaders total,   690 bodies), 12 compiled async, 20 draws skipped (14 library, 6 pipeline)
```

- The leading count is the shader keys that got a library, and the
  parentheses split it by bucket and stage. The time is that of the libraries
  compiled, emission and library build; a key served by a library already
  built counts in its bucket and adds no time. In the pre-warm line the time
  is that of the library build alone: the pre-warm emits every record first
  and gives that time in its own line.
- `pipelines` counts the render pipelines built, primaries and no-color
  siblings alike, with the time of their builds. A pipeline whose AIR was
  refused includes the refused attempt and the build from MSL. The write to
  the shader cache is not in it, and neither is a pipeline that failed.
- Metal compiles to GPU code when it creates the pipeline, in either
  `shader.language`. The library build compiles MSL source to AIR first, but
  only loads AIR, so with `air` nearly all of the time is in the pipelines.
- Both times are sums over the threads that built, not wall time, so with
  several workers they can exceed the time that passed.
- `N shaders shared a library` follows the pipelines when keys of the leading
  count were served by a library already built from the same body, and is
  left out at zero.
- `shaders total` is every shader key the device holds a library for, and
  `bodies` the libraries those keys use, collision builds included. The
  MSL libraries that only a refused pipeline uses are in neither count.
- The tail after the parentheses prints once a library was built with no
  draw waiting or a draw was skipped, and splits the skipped draws by what
  they waited on.

A burst that only builds pipelines or only skips draws prints too, and the
first skipped draw logs one info line, so no draw is left out silently. The
pre-warm logs the same line with `pre-warmed` for `compiled`, followed by its
own `shader_cache: pre-warmed N render pipelines` line, which also gives the
no-color mappings, the startup time, how much of it went into emitting the
shaders, and whether the pre-warm was cancelled.

Native phase durations cross the PE/Unix boundary as nanoseconds in fixed
`repr(C)` output fields, including on failure. Unreached or disabled phases
are zero. `NanosSetTimer` measures each duration in its owning runtime; raw PE
and native ticks are never subtracted.
Collection and slow-event storage also compile out. The prewarm thread recreates
the shader libraries, one per distinct body however many records share it,
and the recorded render pipelines. Emission and native creation run in
device-local batches capped at eight callers, including the coordinator,
and further limited by available CPUs and batch length. Each batch completes
before the next one starts: emission, then libraries, then the PSOs that need
them, with one attempt per resolved PSO key in that startup. A failed worker
spawn reduces concurrency without dropping jobs. Cancellation stops new job
admission and waits for admitted calls before device cleanup; other devices keep
their own workers and stop flags. The encoder
installs their device-local handles and no-color sibling mappings before it
accepts gameplay submissions. Only the prewarm worker owns the startup channel's
sender. A failed thread spawn releases that barrier and starts the encoder cold
with persistent writes disabled, because the cache file was never validated.
Device release cancels and waits for prewarm before encoder cleanup.
Each device therefore creates its whole pipeline set again on the process's one
`MTLDevice`. The Metal HUD's "Pipeline States" figure counts pipeline-state
creations and never falls when one is released, so it rises by one set per
device recreation although no pipeline outlives its device; the per-encoder
`pipelines=` cache size in the `PERF=1` summary is the live count.
The prewarm thread logs startup compilation totals separately, plus elapsed startup time including cache I/O
and compaction, with the emission of the records as its `emit_vs` and
`emit_ps` rows. A stable sidecar lock
serializes reads, append operations and compaction; startup removes unreadable
tails under that lock before another process can append behind them.
Explicit `PERF=0` also overrides an inherited `MTLD3D_PERF` environment variable.

### The shader cache file

`mtld3d_shaders.bin` holds what each shader is emitted from, never emitted
code. A programmable record is the DXSO tokens and the specialization inputs, a
fixed-function record is its key, a pixel record of either kind carries its
`VariantKey` as well, and a pipeline recipe names two shader records and holds
the pipeline state (`mtld3d_core::shader_cache`). Every launch emits every
record, so a change to an emitter needs no change to the file.

The header has one version, `CACHE_FORMAT_VERSION`, for the layout of the
container: the header, the chunk framing and the field framing. A file of
another version is wiped. What a record holds has no version, because its
fields are tagged (`mtld3d_core::tagged`, the tags in
`mtld3d_core::shader_key::fields` and `shader_cache/recipe.rs`):

- A field has a permanent tag. A tag is never given to another field, not even
  after its field is gone.
- A field at its default is left out, and a missing field reads as its default.
- The record's key is the hash of this encoding, so a new field whose default
  means what the shader did without it changes neither the stored records nor
  their keys, and the recipes that name them stay valid.
- A record with a tag the build does not know is dropped alone, and so are the
  recipes that name it, with one log line. The next compaction leaves them out
  of the file, so an older build that opens a newer file loses the newer
  records and keeps the rest.

The tagged encoding is computed for a library miss, a pipeline miss and a
deferred draw. A draw that finds its library and pipeline uses the in-memory
keys and never encodes. A record that does not emit logs one warning and stays
in the file, since another build may emit it.

### Don't hand-roll `rdtsc()` brackets — use `perf::ApiTimer` / `CycleSetTimer` / `CycleAddTimer`

Time measurements that flow into the perf summary go through one of:

- `ApiTimer` — D3D9 vtable entry brackets, accumulates into `api_cycles_by_category[Category]`.
- `CycleAddTimer` — sub-scope inside an outer `ApiTimer`, accumulates into a `*mut u64` field (e.g. `query_wait_cycles`).
- `NanosSetTimer`: elapsed wall time in nanoseconds for native thunk outputs and cold compilation phases.
- `CycleSetTimer` — once-per-frame measurement that overwrites a `*mut u64` field (e.g. `present_block_cycles`, `op_cycles`, `submit_cycles`, `drawable_wait_cycles`, `present_wait_cycles`).

All four read `PERF_TRACKING_ENABLED`, a static `AtomicBool` latched once at
logger initialization from `log_enabled!(target: "mtld3d::perf", Level::Info)`.
A disabled helper reads no clock. The cached gate avoids a filter lookup on
every measurement. On a non-PERF build, the helpers compile to nothing
(`cfg(perf_tracking)`).

The summary itself emits at `info!` on the same target, so the user-facing switch on a `PERF=1` build is a single `RUST_LOG=mtld3d::perf=info` for both the cycle accounting and the rendered grid.

A second cached gate, `PAIR_STATS_ENABLED`, latched from `log_enabled!(target: "mtld3d::d3d9::passes", Level::Trace)`, fronts `bump_pair_stats` and the per-pass / `present_texture=…` / per-RT pair lines that `log_frame_summary` appends after the grid. Those are pass-shape and workload-shape diagnostics — they ride the same `mtld3d::d3d9::passes` target as the per-event pass-break / pass-open probes in `windows/core/src/passes.rs`, not the perf target.

The unix `.so` carries its own `PERF_TRACKING_ENABLED` + `CycleSetTimer` (in `metal/command.rs`) — each cdylib has its own `log` statics so the cache is per-runtime. Each cdylib calls its own `init_tracking_enabled` from logger init.

The two legitimate raw-`rdtsc()` use cases are (a) inside `mtld3d-core::perf` — the helpers themselves, frame/window boundary timestamps, calibration in `tsc.rs` — and (b) rdtsc as a *clock argument*, not a bracket — e.g. `BurstTracker::poll(now, …)` in shader-compile debounce.

## Debugging rendering bugs — shader/pass toolkit

Four off-by-default knobs answer "which shader on which RT produced the bad pixels":

1. **Pass × shader correlation log** — `RUST_LOG=mtld3d::d3d9=debug`. One `debug!` line per unique `(RT size, VS, PS)` triple; shaders tagged `prog 0x…` (content-hash, stable across runs) or `ff 0x…`. Implementation: `FrameEncoder::maybe_log_pass_shader` from `draw::emit_draw`.
2. **MSL dumps** — `RUST_LOG=mtld3d::dxso=trace`. Bracketed by `── VS MSL prog 0x… ──` / `── /VS MSL prog 0x… ──` (and PS). With `shader.language = air` a shader gets one line with its body label and size instead, since a metallib is binary; set `msl` to read the text.
3. **Raw DXSO bytecode dump** — `debug.bytecodeDumpDir = /tmp/mtld3d_shaders` in `mtld3d.conf`, or one-shot via `MTLD3D_CONFIG="debug.bytecodeDumpDir=/tmp/mtld3d_shaders"`. Writes raw LE `u32` token streams to `{vs|ps}_{id:x}.dxso` on `Create*Shader`. Idempotent per id.
4. **Offline disassembler** — `cd windows && cargo run --example disasm --target aarch64-apple-darwin -- /tmp/mtld3d_shaders/ps_<id>.dxso`. Prints raw tokens, parsed IR (`{:#?}` on `DxsoProgram`), and emitted MSL, never AIR. Host-only, no Wine.

Typical workflow:

```sh
RUST_LOG=mtld3d=warn,mtld3d::d3d9=debug,mtld3d::dxso=trace MTLD3D_CONFIG="debug.bytecodeDumpDir=/tmp/mtld3d_shaders" ./<game>.exe > /tmp/trace.log 2>&1
```

Reproduce → grep `pass RT` for suspect ids → grep `── PS MSL <id>` for emitted MSL → `cargo run --example disasm` for deeper analysis → seed a regression test in `windows/core/src/dxso/emit/tests.rs`.

## Debugging heap corruption — `MTLD3D_CRUMB=1` mmap breadcrumb

`unix/shared/src/crumb.rs` is a zero-I/O crash breadcrumb mapped at `Z:\tmp\mtld3d-crumb.bin` (= `/tmp/mtld3d-crumb.bin` under Wine). Probe calls compile to a single `mov [ptr], rax` when enabled and to nothing when disabled.

```sh
MTLD3D_CRUMB=1 make install   # cfg routed through build.rs
./<game>.exe                  # reproduce
xxd /tmp/mtld3d-crumb.bin     # read last-recorded state
```

`MTLD3D_CRUMB=1` is used instead of `RUSTFLAGS="--cfg mtld3d_crumb"` because cargo prefers env `RUSTFLAGS` over `[target.*.rustflags]` (does not merge), so the env approach silently drops the per-target `target-cpu` and `crt-static` flags. `windows/d3d9/build.rs` reads `MTLD3D_CRUMB` and emits the cfg through `cargo:rustc-cfg`, which composes correctly. The other way to add a flag without losing the config-file ones is a `--config` layer, which cargo *does* join into the existing array; that is how the Makefile's `FP=1` appends `-C force-frame-pointers=yes`.

Slot layout (8 bytes each, 128-byte map):

| Off | Writer | Meaning |
|-----|--------|---------|
| `0x00` | encoder | `(frame << 32) \| op_idx` |
| `0x08` | encoder | `Phase` tag (see `Phase` enum in `crumb.rs`) |
| `0x10` | API | `(ApiMethod << 56) \| (level << 48) \| (flags << 16)` for the last Lock/Unlock |
| `0x18` | API | pointer returned to the game from that Lock |
| `0x20` | any | `(thunk_code << 32) \| (status << 8) \| marker` — `0xEE` mid-call, `0xDD` returned |
| `0x28` | any | `unix_call` `params` pointer at entry |
| `0x30` | API | `(seq << 32) \| (tcc_max << 16) \| tcc_last` — `FfVsKey::tex_coord_count` at draw-snapshot capture |
| `0x38` | encoder | same shape, same field at `emit_vs_ff` dispatch |
| `0x40` | API | address of the captured `&FfVsKey` (PE frame storage) |
| `0x48` | encoder | address of the dispatched `&FfVsKey` |
| `0x50` | API | wrapping byte-sum + rotate fingerprint of all FfVsKey bytes at capture |
| `0x58` | encoder | same fingerprint at dispatch — mismatch ⇒ at least one byte changed in transit |

Adding a new probe: define under both `enabled` and `disabled` modules with matching signatures, document the new slot in this table, call directly from the suspect site (no `#[cfg]` at the call site). Single `write_volatile` so the disabled-build optimizer fully elides them. No formatting or syscalls — preserve the zero-cost-when-off contract.
