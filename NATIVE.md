# mtld3d for native macOS hosts

`libd3d9.dylib` is mtld3d's Direct3D 9 implementation as one native macOS
library, without Wine. It is for the native host of a statically recompiled
game: a program that already contains the game's Direct3D 9 client code and
needs something on macOS to answer those calls. The same library answers
Direct3D 8 as well, through `Direct3DCreate8`, on its Direct3D 9 device.

No header ships with it, and it is not a toolkit for writing new Direct3D 9
applications. The host brings its own declarations of the Direct3D 9 types and
interfaces; [Calling without a header](#calling-without-a-header) lists what
they have to match. Building from source is described in the source
repository, <https://github.com/athei/mtld3d>.

The archive holds:

```
libd3d9.dylib    the library, arm64
README.md        this file
mtld3d.conf      sample configuration, every option with its default
LICENSE
```

The debug symbols of the same build are in a second archive, described under
[Debug symbols](#debug-symbols).

## Requirements

- A Mac with Apple Silicon. `CreateDevice` returns `D3DERR_NOTAVAILABLE` when
  the Metal device does not support `MTLGPUFamilyApple2`, and when the process
  has no Metal device.
- macOS 26.0 or later, the deployment target the library is built for.
- An arm64 host process: the library holds the arm64 architecture only.

## Loading

The install name is `@rpath/libd3d9.dylib`. A host that links against it
needs an `LC_RPATH` entry for the directory that holds it, such as
`-Wl,-rpath,@executable_path/../Frameworks` for a copy in an app bundle's
`Contents/Frameworks`. A host can also open it by path with `dlopen` and look
up the functions with `dlsym`.

The library is ad-hoc signed by the linker, with no Team ID. A host built
with the Hardened Runtime and library validation loads it only after signing
it with the host's own identity, as it signs its other bundled libraries.

It is not notarized, so macOS refuses to load a copy that carries the
quarantine mark of a browser download. This removes the mark:

```sh
xattr -d com.apple.quarantine libd3d9.dylib
```

It exports these five functions and no other symbol:

```c
IDirect3D9 *Direct3DCreate9(UINT SDKVersion);
HRESULT Direct3DCreate9Ex(UINT SDKVersion, IDirect3D9Ex **ppD3D);
IDirect3D8 *Direct3DCreate8(UINT SDKVersion);
HRESULT mtld3d_set_lock_memory_source(void *(*reserve)(void *user, size_t len, size_t align),
                                      void *user);
HRESULT mtld3d_set_max_fps(void *device, UINT hz);
```

- `SDKVersion` is not checked.
- `Direct3DCreate9Ex` returns `D3DERR_INVALIDCALL` for a null `ppD3D`.
- `Direct3DCreate8` makes an `IDirect3D9` of its own and wraps it: every
  Direct3D 8 object stands for a Direct3D 9 object of the library and
  converts each call into that object's, so a D3D8 device draws, presents
  and behaves as the library's D3D9 device does, its window, threads, Lock
  memory and configuration included. It returns null when the `IDirect3D9`
  cannot be made.
- `mtld3d_set_lock_memory_source` is optional; [Lock memory](#lock-memory)
  describes it.
- `mtld3d_set_max_fps` changes a device's frame rate limit while it runs;
  [Frame rate limit](#frame-rate-limit) describes it.
- A host that also runs with an older library looks the two `mtld3d_`
  functions up with `dlsym`, which returns NULL for one it lacks.

The library's cursor is an `NSCursor` subclass it registers with the
Objective-C runtime under the fixed name `Mtld3dViewCursor` when it first
shows a cursor. The registration panics, which aborts the process, when a
class of that name already exists. So a process holds one copy of the
library, and the host defines no class named `Mtld3dViewCursor`.

Keep the library loaded until the process exits; do not `dlclose` it. The
AppKit notification observers it installs stay registered for the life of the
process.

The first call to `Direct3DCreate9`, `Direct3DCreate9Ex` or `Direct3DCreate8`
sets up the process, once:

- It makes the Lock memory source final: the host's, if
  `mtld3d_set_lock_memory_source` named one before, else the library's own
  allocator. The log says which.
- It installs the logger, which reads `RUST_LOG` at that moment
  ([log levels](https://github.com/athei/mtld3d/blob/main/docs/ARCHITECTURE.md#logging)).
- It logs the build identity (see [Debug symbols](#debug-symbols)).
- It begins an `NSProcessInfo` activity with `NSActivityUserInteractive` and
  `NSActivityIdleDisplaySleepDisabled` that lasts until the process exits:
  the process stays out of App Nap and the display does not idle to sleep.
  The activity changes no thread's scheduling class, the host's threads
  included.
- It installs no signal or crash handler. The process's signals stay the
  host's.
- It installs no panic hook. A panic inside the library prints Rust's
  default panic message (thread, source location, message) to stderr,
  naming a thread the library did not start `<unnamed>`, then aborts the
  process with `SIGABRT`. Nothing of it reaches the log file, and a Rust
  host's own panic hook does not run, because the library carries its own
  copy of the Rust standard library.

## A minimal sequence

On the main thread:

1. Create the shared `NSApplication`, then the window and the `NSView` the
   game draws into.
2. Call `Direct3DCreate9(D3D_SDK_VERSION)`.
3. Call `CreateDevice` with adapter 0, `D3DDEVTYPE_HAL`, the view as the focus
   window and `D3DCREATE_HARDWARE_VERTEXPROCESSING`. In the present
   parameters, set `hDeviceWindow` to the view, `Windowed` to `TRUE` and the
   back buffer size to 0x0, which takes the view's size.
4. Draw, then call `Present(NULL, NULL, NULL, NULL)`.
5. `Release` the device, then the interface.

`CreateDevice` returns `D3DERR_INVALIDCALL` for any adapter but 0.

## The device window

Pass an `NSView *` where Direct3D 9 takes an `HWND`: in `hDeviceWindow`, or
as the focus window with `hDeviceWindow` NULL. The focus window is otherwise
only reported back by `GetCreationParameters`. A `Reset` whose
`hDeviceWindow` names another view moves the device to that view.

`Windowed` must be `TRUE`. `CreateDevice`, `CreateDeviceEx`, `Reset` and
`ResetEx` return `D3DERR_INVALIDCALL` for `Windowed = FALSE`, with a log line,
and the library never sets a display mode. Fullscreen is the host's: it makes
the window fullscreen, and the device follows the view's size.

`CreateDevice` retains the view and adds a subview of its own to it:

- The subview is backed by a `CAMetalLayer`, starts at the view's bounds and
  resizes with the view through AppKit autoresizing (width and height
  sizable).
- It goes on top of the view's subviews at that moment. A subview the host
  adds later draws over it.
- From the first `ShowCursor(TRUE)` after `SetCursorProperties` on, it
  carries an `NSTrackingArea` for the Direct3D 9 cursor.

The host:

- Keeps `autoresizesSubviews` on for the view, its default. The subview
  follows the view only through autoresizing.
- Leaves the subview and its layer alone: no removing, moving, resizing or
  reconfiguring them.
- Changes the view's frame on the main thread only, as AppKit requires.

The view has to be alive at each call that names it. After that, the
library's retain keeps it alive. The device's last `Release` removes the
subview and releases the view.

What the window handle holds decides the result:

| Handle | Result |
| --- | --- |
| An `NSView`, or an instance of a subclass | Accepted |
| Another Objective-C object, an `NSWindow` included | `D3DERR_INVALIDCALL` from `CreateDevice`, `CreateDeviceEx`, `Reset`, `ResetEx` and `CreateAdditionalSwapChain`, with a warning in the log |
| A pointer that is no live Objective-C object, such as a freed view or an integer handle | Not detected: the library retains it as an Objective-C object, which is undefined behavior |

## Threads

AppKit work runs on the main thread. These calls do theirs there and wait for
it:

- `CreateDevice` and `CreateDeviceEx`
- `Reset` and `ResetEx`
- `CreateAdditionalSwapChain`
- the device's last `Release`, which can be that of a texture or another
  resource that still held the device, or a draw that moves a texture to
  another device

Called on the main thread, they do the work in place. Called on another
thread, they queue it on the main dispatch queue and block until it has run.
The main thread then has to run its run loop meanwhile, through
`[NSApp run]` or a loop that calls
`CFRunLoopRunInMode(kCFRunLoopDefaultMode, …)`.

Never block the main thread on a thread that is inside one of these calls,
for example by joining it or by waiting on a lock it holds: both threads then
wait forever.

`Present`, `SetCursorProperties` and `ShowCursor` never wait for the main
thread. The cursor they change reaches the view at the main thread's next turn
of its run loop.

A device used from more than one thread needs `D3DCREATE_MULTITHREADED`, as
on Windows. Each device starts threads of its own in the host's process, for
encoding, submission, presentation and shader compilation. The ones a frame
waits on (the encoder, submit and presenter threads and the shader compile
workers) run at the `QOS_CLASS_USER_INTERACTIVE` scheduling class, which each
sets for itself as it starts; the others keep the default class. The library
changes the class of no thread it did not start, the host's threads included.

## Lock memory

By default the memory behind `Lock` pointers comes from the library's own
allocator, anywhere in the process. A host that needs those pointers inside a
range of its own, such as the address window of a 32-bit guest, calls
`mtld3d_set_lock_memory_source(reserve, user)` before the first
`Direct3DCreate9`, `Direct3DCreate9Ex` or `Direct3DCreate8`:

- It returns `D3D_OK` the first time.
- It returns `D3DERR_INVALIDCALL` and changes nothing for a null `reserve`,
  for a second call, and for a call after the first `Direct3DCreate9`,
  `Direct3DCreate9Ex` or `Direct3DCreate8`.

From then on, the system-memory copy of every texture, surface, vertex buffer
and index buffer, which `Lock` points into, comes from `reserve`, and so do
the read-back pages of the API side. The rest of the library's memory stays on
its own allocator: the copies an `Unlock` or a texture upload hands to the
encoder, which the program never sees, and the encoder's staging.

What `reserve(user, len, align)` is asked for and has to do:

- `user` is the value given to `mtld3d_set_lock_memory_source`.
- `len` equals `align`, a power of two of 16 MiB or more. A copy larger than
  16 MiB asks for the next power of two.
- It returns the start of `len` bytes aligned to `align`, readable and
  writable, that nothing else uses, or NULL.
- The library never hands the memory back. On pages it stops using it calls
  `madvise(MADV_FREE_REUSABLE)`, and `madvise(MADV_FREE_REUSE)` when it uses
  them again; it never calls `mprotect`, `munmap` or `mmap` on that memory.
- It is called only from a host thread inside a call into the library that
  needs new memory, on that thread, with the library's Lock memory lock held.
  It must not call into the library, and must not wait for a lock that a
  thread can hold while it calls into the library.

A host that runs the guest under a lock of its own holds that lock across
each whole call into the library and does not release it inside the call.
Otherwise `reserve`, waiting for that lock under the Lock memory lock, and a
thread that holds it and allocates Lock memory wait for each other forever.
Waits inside the library, such as the main-thread hop of `CreateDevice` from
another thread ([Threads](#threads)), then hold the host's lock for their
duration.

When `reserve` returns NULL:

- A create that needs the memory for the resource's system-memory copy, such
  as `CreateTexture` in `D3DPOOL_MANAGED`, returns `E_OUTOFMEMORY` and hands
  back no object.
- Any other call that needs it, such as a `Lock` with `D3DLOCK_DISCARD` that
  takes new memory, panics. The library installs no panic hook, as the
  first-call setup above says: Rust's panic message goes to stderr, then the
  process aborts with `SIGABRT`.

## Frame rate limit

`mtld3d_set_max_fps(device, hz)` sets the device's frame rate limit in Hz from
the next `Present` on. `device` is an `IDirect3DDevice9`, an
`IDirect3DDevice9Ex` or an `IDirect3DDevice8` of the library.

- It takes the place of `present.maxFps`, which stays the value every device
  starts with. A `Reset` keeps the limit that was set.
- 0 removes the limit.
- As with `present.maxFps`, the lower of the limit and the rate of the
  presentation interval applies, and under `present.clock` it limits only
  `D3DPRESENT_INTERVAL_IMMEDIATE`.
- It returns `D3D_OK`, or `D3DERR_INVALIDCALL` for NULL and for an object that
  is no device of the library.

When a new limit takes effect:

- The library derives the new time between presents on the main thread, so the
  first `Present` after the call can still be paced by the old limit when the
  main thread does not run its run loop before that frame is presented.
- A frame given to `Present` before the call is not taken back. One that
  already waits for its time waits it out under the old limit.

Threads:

- It follows the rule of the device's own methods, so another thread may call
  it on a `D3DCREATE_MULTITHREADED` device. A device without the flag has no
  lock to wait for.
- With the flag it waits for a `Present` or `Reset` in progress on another
  thread. Behind a `Present` that is usually about one frame, 200 ms at 5 Hz,
  longer when the render thread takes the lock again first.
- The main thread must not call it while another thread may be in
  `CreateDevice`, `Reset` or the last `Release` of that device: those wait for
  the main thread, so both would wait forever ([Threads](#threads)).

## Back buffer size

Sizes are in pixels: a view of 800x600 points in a window on a 2x display
gets a 1600x1200 back buffer.

- A width or height of 0 in `CreateDevice` or `Reset` takes the view's bounds
  in backing pixels. The call writes the size it used back into the present
  parameters.
- An explicit size is used as given. `Present` scales the frame to fill the
  view.
- When the view changes size, the next `Present` resizes the back buffer and
  the automatic depth-stencil surface to the view's new size in pixels, after
  an explicit size too. Render states, bindings and resources stay. While
  render target 0 is the back buffer, the viewport and the scissor rectangle
  are set to the new size.
- A `Reset` to an explicit size after the view changed size keeps that size
  at the next `Present`.
- A change of the window's backing scale resizes the back buffer the same
  way, at a `Present` after the library has seen the change.
- A device that has made an additional swap chain keeps its back buffer size
  until `Reset`.
- With a size of 0, a view with an empty area makes `CreateDevice` and
  `Reset` return `D3DERR_INVALIDCALL`.

## Calling without a header

The library implements the interfaces of the Windows SDK's `d3d9.h`, and
through `Direct3DCreate8` those of `d3d8.h`, with each interface's methods in
that header's order. A COM object's first word points at its table of
function pointers, and `this` is each method's first argument. Every
function and method uses the Apple arm64 C calling convention: `WINAPI` and
`STDMETHODCALLTYPE` stand for nothing. A C++ host that calls through its own
class declarations has to make sure they compile to this layout.

The method counts, `IUnknown`'s three included, are a check for a host's
declarations:

| Interface | Methods |
| --- | --- |
| `IDirect3D9` | 17 |
| `IDirect3D9Ex` | 22 |
| `IDirect3DDevice9` | 119 |
| `IDirect3DDevice9Ex` | 134 |
| `IDirect3DSwapChain9` | 10 |
| `IDirect3DSwapChain9Ex` | 13 |
| `IDirect3D8` | 16 |
| `IDirect3DDevice8` | 97 |
| `IDirect3DSwapChain8` | 5 |

The Windows integer types keep their Windows widths, which differ from the C
types of the same name on macOS, where `long` is 64 bits:

| Type | Width |
| --- | --- |
| `DWORD`, `UINT`, `ULONG`, `D3DCOLOR`, `D3DFORMAT` and the other enums | 32-bit unsigned |
| `LONG`, `INT`, `HRESULT` | 32-bit signed |
| `BOOL` | 32-bit signed, not C `bool` |
| `HWND`, `HANDLE`, `HMONITOR`, `HDC` | pointer, 64 bits |
| `LARGE_INTEGER` | 64 bits, 8-byte aligned |
| `GUID` | 16 bytes: 32-bit, 16-bit and 16-bit fields, then 8 bytes |

Structures have natural alignment, with no packing directive, as a Windows
x64 compiler lays them out:

| Structure | Layout |
| --- | --- |
| `D3DPRESENT_PARAMETERS` | 64 bytes, `hDeviceWindow` at offset 32 |
| `D3DLOCKED_RECT` | 16 bytes, `pBits` at offset 8 |
| `D3DPRESENTSTATS` | 32 bytes, `SyncQPCTime` at offset 16 |
| `D3DADAPTER_IDENTIFIER9` | `DriverVersion` at offset 1056; the library writes 1100 bytes |
| `D3DDISPLAYMODEEX` | 24 bytes, and `Size` must be 24 |
| `D3DPRESENT_PARAMETERS8` | 56 bytes, `hDeviceWindow` at offset 24 |
| `D3DADAPTER_IDENTIFIER8` | `DriverVersion` at offset 1024; the library writes 1068 bytes |

- Every enum value, flag and structure field is the Windows SDK's, from
  `d3d9.h`, `d3d9types.h` and `d3d9caps.h`, and for Direct3D 8 from `d3d8.h`,
  `d3d8types.h` and `d3d8caps.h`. A D3D8 vertex-shader handle is a 32-bit
  `DWORD`, as in `d3d8.h`: the library hands out small handles, not addresses.
- No method takes a wide string. The strings in `D3DADAPTER_IDENTIFIER9` are
  8-bit `char` arrays.
- The result codes are those of `d3d9.h`: `D3DERR_INVALIDCALL` is
  `0x8876086C`, `D3DERR_NOTAVAILABLE` is `0x8876086A`.
- Every pointer the library returns, `Lock` results included, is a 64-bit
  address in the host process. `Lock` results lie in the memory of the Lock
  memory source when the host named one ([Lock memory](#lock-memory)).

## Configuration and logging

The header of the `mtld3d.conf` beside this file says where the options come
from and which wins, and the comment on each key says what it does and its
default. In a native host:

- Where the comments say the game's `.exe`, read the host executable:
  `mtld3d.conf`, the log directory `mtld3d-logs` and the shader cache file
  `mtld3d_shaders.bin` all sit in its directory by default, which in an app
  bundle is `Contents/MacOS`.
- When that directory cannot be written, the log goes to stderr, as the
  comment on `log.dir` says, and the library runs without the cache, which it
  logs. Set `log.dir` and `shaderCache.dir` to absolute directories the host
  owns. An app bundle needs both even where it can be written: a file added
  under `Contents/MacOS` breaks the bundle's code signature.
- The log file is `<stem>-<pid>.log`, where `<stem>` is the host
  executable's file name up to its last dot: `My.Game` logs as
  `My-<pid>.log`.
- A host whose own files in the log directory are named
  `<stem>-<number>.log` has them counted in the library's log retention (the
  comment on `log.dir`), so it gives the library a directory of its own.
- Of the built-in game profiles only `csgo`, `dungeon-siege-2`, `left4dead`
  and `postal2` can match, by their Steam identities, since the others need a
  Windows version resource or a PE header: `csgo` matches an executable named
  `csgo.exe` whose `SteamAppId` environment variable is `4465480` or `730`,
  `dungeon-siege-2` one named `DungeonSiege2.exe` or `DS2VideoConfig.exe`
  under `39200`, `left4dead` one named `left4dead.exe` under `500`, and
  `postal2` one named `Postal2.exe` under `223470`.

## Differences from Direct3D 9 on Windows

Fullscreen, window handles and the back buffer's size differ as the sections
above say. The rest:

| Area | The native library | Result |
| --- | --- | --- |
| Display modes | `GetAdapterModeCount`, `EnumAdapterModes` and `GetAdapterDisplayMode` report the main display's modes from CoreGraphics, in pixels, at 32 bits per pixel | `D3D_OK` |
| `GetDC` | Refused, logged once | `D3DERR_INVALIDCALL` |
| Shared resources, slot holding null | An extended device's create in `D3DPOOL_DEFAULT` whose `*pSharedHandle` holds null, once its arguments pass the checks of a create without a handle, creates the resource unshared and leaves the slot null, logged once | `D3D_OK` |
| Shared resources, slot holding a handle | An extended device's create in `D3DPOOL_DEFAULT` whose `*pSharedHandle` holds a handle opens nothing, logged once: a `CreateTexture` or `CreateOffscreenPlainSurface` once its arguments pass the checks of a create without a handle, except as the next row says, and any other create at once | `D3DERR_NOTAVAILABLE` |
| Shared textures, the exception | That create of one level of `D3DFMT_A8R8G8B8` or `D3DFMT_X8R8G8B8` with usage 0 or `D3DUSAGE_RENDERTARGET`, where `*pSharedHandle` holds a non-null value that is wider than 32 bits or has bits 30 and 31 clear, logged once | `D3DERR_INVALIDCALL` |
| Shown cursor | From the first `ShowCursor(TRUE)` after `SetCursorProperties` on, the cursor is an `NSCursor`, shown while the pointer is over the device's view and the view's window is the key window; elsewhere the host's cursor shows | `D3D_OK` from `SetCursorProperties` |
| Hidden cursor | After that first show, `ShowCursor(FALSE)` shows a blank `NSCursor` over the view | the previous visibility, as on Windows |
| Released device | After the device's last `Release`, the arrow replaces its cursor if that cursor was current | none |
| `SetCursorPosition` | Does not move the pointer, logged once | none, the method returns nothing |
| Software cursor | `cursor.software` is ignored, which `CreateDevice` logs | none |
| `Present` arguments | `pSourceRect`, `pDestRect`, `hDestWindowOverride` and `pDirtyRegion` are ignored, each logged once; the whole back buffer fills the device's view | `D3D_OK` |
| Additional swap chains | A swap chain on another view presents into the device's view, logged once | `D3D_OK` |
| `GetAdapterMonitor` | Returns NULL, logged once | NULL |
| `GetAdapterLUID` | Writes a zero LUID | `D3D_OK` |
| Other `d3d9.dll` exports | `D3DPERF_*`, `Direct3DShaderValidatorCreate9`, `PSGPError`, `PSGPSampleTexture`, `DebugSetLevel`, `DebugSetMute` and `Direct3D9EnableMaximizedWindowedModeShim` do not exist | `dlsym` returns NULL |

## Debug symbols

The symbols ship beside this archive, in `mtld3d-native-d3d-debug.tar.xz` of
the same release:

```
libd3d9.dylib.dSYM    the debug information of this archive's libd3d9.dylib
BUILD                 the build identity, the tag of the release
```

The log names the build near its start:

```
mtld3d.so <release> <uuid> initialized as aarch64
d3d9 <release> <uuid> linked into the host as aarch64
```

`<release>` matches `BUILD`. `<uuid>` is the library's Mach-O UUID, the same in
both lines. A `.dSYM` symbolicates the library whose UUID it carries and no
other: `dwarfdump --uuid` prints the UUID of each, so
`dwarfdump --uuid libd3d9.dylib libd3d9.dylib.dSYM` shows whether they belong
together.

## License and problems

mtld3d is under the zlib license, in `LICENSE`. Report problems at
<https://github.com/athei/mtld3d/issues>, with the log file of the run.
