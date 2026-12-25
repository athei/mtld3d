# mtld3d

Direct3D 9 for Wine on macOS, backed by Metal.

mtld3d replaces Wine's `d3d9.dll`. The PE side implements the
application-facing D3D9 API and records commands for the native Unix runtime,
which translates them into Metal command buffers and submits them. The goal is
the fastest Direct3D 9 implementation for Wine on macOS. For 32-bit games,
mtld3d also ships a `d3d8.dll`: a Direct3D 8 frontend that converts each call
and runs it on mtld3d's `d3d9.dll`.
Every other Direct3D version is a non-goal: D3D10 and later are already served
on macOS by Apple's D3DMetal and by DXMT.

Conformance serves speed: where matching D3D9 exactly would cost frame time
and no game breaks, speed wins. Those trades are listed in
[`docs/STATUS.md`](docs/STATUS.md#kept-divergences).

## Features

- **Shader translation.** Shader Model 1 to 3 and the fixed-function
  pipeline are translated to Metal Shading Language by mtld3d's own
  translator.
- **Multithreading.** The game's thread records each draw and state change into
  fixed records. Translation into Metal, submission and presentation run in a
  three-thread pipeline in the native Unix library. The game's `Present` waits
  until no more than the device's maximum frame latency of frames, three by
  default, are still on their way to the screen, so a GPU-bound game does not
  run further ahead and its input latency stays bounded. Those threads and the
  shader workers take no address space from a 32-bit game, and under an arm64
  Wine they run as native arm64 code.
- **Background shader builds.** Shaders and pipelines a game uses for the
  first time build on worker threads. A frame waits once for all the builds
  it needs, not once per draw, and a pipeline whose shaders are ready builds
  ahead of shaders still queued. Asynchronous compilation goes further on a
  cold cache: a draw into a target the game rebuilds every frame is skipped
  for a frame or two instead of waited for, so the game does not stutter.
  Asynchronous compilation is on by default. Turned off, those draws wait
  with the rest.
- **Shader cache.** On by default. Translated shaders and pipelines are kept
  in a file, next to the game unless `shaderCache.dir` names another
  directory, and built again before the first frame of the next launch, so
  combinations seen before do not compile during play. Turned off, every
  launch compiles on first use.
- **Frame pacing.** Vsync and the frame cap both use Metal's minimum-duration
  present. Unlike pacing the game's thread or enabling display sync on the
  Metal layer, this works with ProMotion: the panel follows whatever rate the
  game sustains below its maximum. Vsync follows the game's present interval,
  and in fullscreen the refresh rate the game asked for: it is set as the
  display mode's rate, and where the display keeps its own, frames land on
  every Nth refresh when the display's rate is a whole multiple of it; the
  frame cap is off by default. For a game that counts presents as its clock,
  `present.clock` releases each present on a clock at the rate the game
  expects, such as 59.94 Hz, whatever the display runs; it is off by
  default.
- **Upscaling.** Off by default. The game can render below the presented size
  and have MetalFX's spatial scaler upscale the result. A mip LOD bias, on by
  default, keeps texture detail at the presented size; turned off, textures
  are sampled for the smaller render size.
- **HDR output.** On by default. On a display with EDR headroom the frame is
  expanded into that headroom by inverse tone mapping that follows the live
  headroom: the screen's SDR white stands for 203 nits of the HDR picture,
  the frame's white reaches the headroom, and no pixel's luminance is lower
  than in the SDR picture. Turned off, or on a display without EDR headroom,
  the frame is presented as SDR.
- **Software cursor.** The cursor is drawn in its own overlay window
  independently of the game's frames, so it is not tied to the frame rate
  and has hardware-cursor latency. Under HDR it is tone-mapped like the
  frame, where the macOS cursor stays at SDR brightness. Showing or hiding it
  does not delay the next present by a refresh as the hardware cursor does.
  Off by default, because its window takes the game window off the direct
  path to the display. It can be turned on whenever HDR output is active, or
  always. Turned off, the game gets the hardware cursor, unless it is
  fullscreen, hides the Windows cursor and still positions its own.
- **Game profiles.** The few games that need settings of their own get a
  built-in profile.

Every switch, with its default, is in [`mtld3d.conf`](mtld3d.conf).
[`docs/STATUS.md`](docs/STATUS.md) lists what is implemented, what is not
yet, what never will be, and the divergences from D3D9 kept on purpose.

## Requirements

- A Mac with Apple Silicon. On any other Metal device `CreateDevice` fails
  with `D3DERR_NOTAVAILABLE`.
- macOS 26.4 or later, the oldest macOS Mach9 v0.4.0 and CrossOver Preview
  run on. Mach9 v0.8.1, the release CI pins, needs macOS 27.
- An arm64 Wine, which runs x86 games through FEX and loads an ARM64X build
  of mtld3d into 64-bit games. The primary target is the Wine engine of
  [Mach9](https://github.com/athei/mach9) v0.8.1, the release CI pins. An
  arm64 bottle of CrossOver Preview also works. An x86_64 Wine cannot load
  mtld3d.
- A 64-bit prefix or bottle. 32-bit games run in it through WoW64.

## Installation

Download `mtld3d.tar.xz` from
[GitHub Releases](https://github.com/athei/mtld3d/releases). It installs
either as a Wine builtin, replacing the stock d3d9 of a Wine tree you own, or
as a native DLL override per prefix, which is the route for CrossOver
Preview. [`INSTALL.md`](INSTALL.md), also inside the bundle, has the steps
for both.
Its [Fullscreen](INSTALL.md#fullscreen) section shows how to keep a
fullscreen game's mode change virtual.

For Steam games under NotProton, `mtld3d-notproton.tar.xz` is a plugin that
adds a switch and settings to the game's Compatibility page. HDR is off there
until you turn it on. [`INSTALL.md`](INSTALL.md#notproton) has the command that
installs it.

## Native library for recompiled games

mtld3d also builds as `libd3d9.dylib`, the same Direct3D 9 implementation as
one native macOS library that runs without Wine, for the native host of a
statically recompiled game. It answers Direct3D 8 as well, through
`Direct3DCreate8`. Each release carries it as
`mtld3d-native-d3d.tar.xz`, with its symbols in
`mtld3d-native-d3d-debug.tar.xz`, on
[GitHub Releases](https://github.com/athei/mtld3d/releases).
[`NATIVE.md`](NATIVE.md), the archive's `README.md`, says what it is for, how
a host loads and calls it and where it differs from Direct3D 9 on Windows.

## Configuration

mtld3d reads `mtld3d.conf` from the directory of the game's `.exe` at every
`Direct3DCreate9` and keeps it for that interface and its devices. A missing
file means defaults. The environment sets the same options in two ways:

- One variable per option, `MTLD3D_CONFIG_` and the option's key in upper case
  with its dots as underscores: `MTLD3D_CONFIG_COLOR_HDR_ENABLE=false`.
- `MTLD3D_CONFIG`, which takes the entries of the file, separated by
  semicolons: `MTLD3D_CONFIG="color.hdr.enable=false;present.maxFps=60"`.

Each option is resolved from five layers. A later layer wins, key by key:

1. The built-in default.
2. The built-in profile for the running game, if there is one.
3. `mtld3d.conf`.
4. The option's own `MTLD3D_CONFIG_<KEY>` variable.
5. `MTLD3D_CONFIG`.

A profile matches on the executable name plus the version resource its
vendor linked in, or the Steam app id for an executable that carries no
version resource, or, for a build with neither, the executable's link stamp
and size. The log names the profile that matched and what it matched on. The
[sample `mtld3d.conf`](mtld3d.conf) documents every option, its default and
why it exists. [`app_profile.rs`](windows/core/src/app_profile.rs) lists the
profiles and the reason for each setting they make.

## Logs, games and bug reports

Every process writes `mtld3d-logs/<exe>-<pid>.log` next to the executable,
never to the standard streams. `RUST_LOG` filters it: unset, everything logs
at `info`, and `RUST_LOG=mtld3d=warn` quiets the whole project. The log
targets, the levels and the Ctrl+Shift+P frame capture are described in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#logging). The capture hotkey
is a letter chord because no Ctrl+Shift function-key chord is free: a bare
F12 is Steam's default screenshot key, the Metal HUD's menu takes Shift+F8 to
Shift+F12 and Ctrl+Shift+F9 to Ctrl+Shift+F12, and macOS takes its Ctrl+F1 to
Ctrl+F8 keyboard-navigation shortcuts even with Shift held, all before the
game sees the key. P sits at the same place on the common layouts (QWERTY,
QWERTZ and AZERTY). The chord takes the Control key, not Command, and holding
Command blocks it, since Wine's Mac driver reports Command as Alt.

[`docs/GAMES.md`](docs/GAMES.md) lists the games tested so far and
[how to report one](docs/GAMES.md#reporting-a-game) that fails. Each release
also carries `mtld3d-debug.tar.xz`, the symbols that make a crash in a log
readable. If mtld3d does not seem to load at all, start with the
[Troubleshooting](INSTALL.md#troubleshooting) section of `INSTALL.md`.

## Building from source

```sh
make setup        # once: toolchains and the pinned Mach9 Wine
make              # build every shipped binary
make install      # install into the Wine tree WINE_SDK names
```

`WINE_SDK` names the Wine the build installs into and builds against: the
arm64 Wine of a Mach9 release. Unset, it is the one of the release the
Makefile pins, which the Makefile fetches into the repository's git
directory; `make install` then writes into that tree, so name the Wine you
play from in `WINE_INSTALL_DIR`. The ARM64X build also needs
[llvm-mingw](https://github.com/mstorsjo/llvm-mingw) 20260826 or newer
(`LLVM_MINGW`) and LLD 23 or newer (`ARM64X_LLD`).
[`docs/BUILDING.md`](docs/BUILDING.md) covers the prerequisites, the tests,
the arm64 Wine and the release bundle.

## Architecture

![Component diagram: game.exe calls d3d9.dll through the D3D9 COM API;
d3d9.dll, which links mtld3d-core, records each frame and calls the function
mtld3d_unix_call exported by mtld3d.dll; mtld3d.dll crosses the Wine PE/Unix
boundary into mtld3d.so, the native runtime, whose encoder, submit, presenter
and worker threads drive Metal. The PE side is i386 for a 32-bit game and
ARM64X for an x64 game, one chain per architecture; the host side is arm64
Mach-O.](docs/architecture.svg)

`d3d9.dll` implements the COM API, keeps the state the game can observe, and
records each frame into fixed records. `mtld3d.dll` is the PE shim that owns
Wine's unix-call globals. `mtld3d.so` is the native runtime on the host: an
encoder thread translates the recorded frame into Metal commands, a submit
thread commits them, a presenter thread presents, and worker threads compile
shaders and pipelines and prewarm the shader cache.
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) has the boundary contract, the
threading model and the debugging toolkits.

## Contributing

[`CONTRIBUTING.md`](CONTRIBUTING.md) is the operating manual, and
[`docs/CONVENTIONS.md`](docs/CONVENTIONS.md) holds the code rules.

## License

[zlib](LICENSE).
