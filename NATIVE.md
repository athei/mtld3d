# mtld3d for native macOS hosts

`libd3d9.dylib` is mtld3d's Direct3D 9 implementation as one native macOS
library, without Wine. It is for the native host of a statically recompiled
game: a program that already contains the game's Direct3D 9 client code and
needs something on macOS to answer those calls.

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
up the two functions with `dlsym`.

The library is ad-hoc signed by the linker, with no Team ID. A host built
with the Hardened Runtime and library validation loads it only after signing
it with the host's own identity, as it signs its other bundled libraries.

It exports these two functions:

```c
IDirect3D9 *Direct3DCreate9(UINT SDKVersion);
HRESULT Direct3DCreate9Ex(UINT SDKVersion, IDirect3D9Ex **ppD3D);
```

- `SDKVersion` is not checked.
- `Direct3DCreate9Ex` returns `D3DERR_INVALIDCALL` for a null `ppD3D`.

Its other four exported symbols belong to its cursor class, the `NSCursor`
subclass `Mtld3dViewCursor`: `__CLASS_Mtld3dViewCursor`,
`__IVAR_OFFSET_Mtld3dViewCursor`, `__DROP_FLAG_OFFSET_Mtld3dViewCursor` and
`__REGISTER_CLASS_Mtld3dViewCursor`. The library registers that class with
the Objective-C runtime under its fixed name when it first shows a cursor, and
the registration panics, which aborts the process, when a class of that name
already exists. So a process holds one copy of the library, and the host
defines no class named `Mtld3dViewCursor`.

Keep the library loaded until the process exits; do not `dlclose` it. The
AppKit notification observers it installs stay registered for the life of the
process.

The first call to either function sets up the process, once:

- It installs the logger, which reads `RUST_LOG` at that moment.
- It logs the build identity (see [Debug symbols](#debug-symbols)).
- It begins an `NSProcessInfo` activity with `NSActivityUserInteractive` and
  `NSActivityIdleDisplaySleepDisabled` that lasts until the process exits:
  the process stays out of App Nap and the display does not idle to sleep.
- It installs no signal or crash handler. The process's signals stay the
  host's.
- It installs no panic hook: a panic inside the library prints
  `thread '<name>' (<id>) panicked at <file>:<line>:<column>:` and the
  message to stderr, with `<unnamed>` for a thread the library did not
  start, and then aborts the process with `SIGABRT`, writing nothing to the
  log file.

Every call to either function reads the configuration again (see
[Configuration and logging](#configuration-and-logging)).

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
`ResetEx` return `D3DERR_INVALIDCALL` for `Windowed = FALSE`, with a log line.
Fullscreen is the host's: it makes the window fullscreen, and the device
follows the view's size.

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
- the device's last `Release`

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
on Windows. Each device starts its own threads for encoding, submission,
presentation and shader compilation.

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

The library implements the interfaces of the Windows SDK's `d3d9.h`, with each
interface's methods in that header's order. A COM object's first word points
at its table of function pointers, and `this` is each method's first
argument. Every function and method uses the Apple arm64 C calling
convention: `WINAPI` and `STDMETHODCALLTYPE` stand for nothing. A C++ host
that calls through its own class declarations has to make sure they compile to
this layout.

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

- Every enum value, flag and structure field is the Windows SDK's, from
  `d3d9.h`, `d3d9types.h` and `d3d9caps.h`.
- No method takes a wide string. The strings in `D3DADAPTER_IDENTIFIER9` are
  8-bit `char` arrays.
- The result codes are those of `d3d9.h`: `D3DERR_INVALIDCALL` is
  `0x8876086C`, `D3DERR_NOTAVAILABLE` is `0x8876086A`.
- Every pointer the library returns, `Lock` results included, is a 64-bit
  address in the host process.

## Configuration and logging

The options come from four layers, each overriding the one before:

1. The defaults.
2. A built-in game profile, when one matches. A profile matches an executable
   by its name and by its Windows version resource or the `SteamAppId`
   environment variable, so in a native host only one can match: `csgo`, for
   an executable named `csgo.exe` with `SteamAppId` set to `4465480` or `730`.
3. `mtld3d.conf` in the directory of the host executable, which is
   `Contents/MacOS` in an app bundle. A missing file means the defaults.
4. `MTLD3D_CONFIG` in the environment: `key=value` entries separated by
   semicolons, in the file's syntax, such as
   `MTLD3D_CONFIG="log.dir=/tmp/mylogs;shaderCache.enable=false"`.

The file and the variable are read at every `Direct3DCreate9` and
`Direct3DCreate9Ex`, and the interface and the devices it creates keep what
was read. The shipped `mtld3d.conf` documents every option with its default.
Two that a host is likely to set:

| Option | Default | Effect |
| --- | --- | --- |
| `log.dir` | `mtld3d-logs` beside the executable | The log directory, relative to the executable's directory or absolute |
| `shaderCache.enable` | `true` | The shader and pipeline cache, `mtld3d_shaders.bin` beside the executable |

Both defaults sit beside the executable, which in an app bundle is
`Contents/MacOS`:

- A log directory that cannot be created there sends the log to stderr, with
  a line saying why. Set `log.dir` to an absolute path the host owns.
- The cache file has no other location. When it cannot be written, the
  library logs a warning and runs without the cache. `shaderCache.enable=false`
  turns the cache off.

Logging:

- Every process writes `<stem>-<pid>.log` into the log directory, at level
  `info` with no setting. `<stem>` is the executable's file name up to its
  last dot: `My.Game` logs as `My-<pid>.log`.
- Lines go to stderr when the directory cannot be created or the file cannot
  be opened.
- `RUST_LOG` sets the level, such as `RUST_LOG=mtld3d=warn` for warnings and
  errors only, or `RUST_LOG=off` for no log at all. The library reads it once,
  at the first `Direct3DCreate9` or `Direct3DCreate9Ex`.
- Once the log file exists, it stays the process's log: a later call that
  names another directory does not move it. While the log goes to stderr, a
  later call that names a usable directory moves it into a file there.
- Creating its log file, the library counts every entry ending in `.log` in
  the directory, whoever wrote it, and removes the oldest beyond the ten
  newest. It treats `.gputrace` entries the same way when it writes a GPU
  trace. Give the library a log directory of its own, not the host's.

## Differences from Direct3D 9 on Windows

| Area | The native library | Result |
| --- | --- | --- |
| Fullscreen | `Windowed = FALSE` is refused by `CreateDevice`, `CreateDeviceEx`, `Reset` and `ResetEx`; no display mode is ever set | `D3DERR_INVALIDCALL` |
| Display modes | `GetAdapterModeCount`, `EnumAdapterModes` and `GetAdapterDisplayMode` report the main display's modes from CoreGraphics, in pixels, at 32 bits per pixel | `D3D_OK` |
| Window handles | An `NSView *` stands in for an `HWND`; another Objective-C object is refused | `D3DERR_INVALIDCALL` |
| View resize | The back buffer follows the view's size at the next `Present`, without a `Reset` | `D3D_OK` |
| `GetDC` | Refused, logged once | `D3DERR_INVALIDCALL` |
| Shared textures | An extended device's `CreateTexture` in `D3DPOOL_DEFAULT` with a non-null `pSharedHandle` creates no texture: once its arguments pass the checks of a create without a handle, it is refused, logged once, except as the next row says | `D3DERR_NOTAVAILABLE` |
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
| Other `d3d9.dll` exports | Only `Direct3DCreate9` and `Direct3DCreate9Ex` exist. `D3DPERF_*`, `Direct3DShaderValidatorCreate9`, `PSGPError`, `PSGPSampleTexture`, `DebugSetLevel`, `DebugSetMute` and `Direct3D9EnableMaximizedWindowedModeShim` do not | `dlsym` returns NULL |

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
