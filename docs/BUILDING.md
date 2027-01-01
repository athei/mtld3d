# Building mtld3d

How to build mtld3d from source, install it into a Wine tree, run the gates
and tests, and pack a release. Every target and variable is documented in the
[Makefile](../Makefile) beside its definition; this file describes the
workflow and points there for the details.

## Prerequisites

- The Xcode Command Line Tools (`xcode-select --install`), for `clang`,
  `dsymutil` and `git`.
- [rustup](https://rustup.rs). `make setup` installs the toolchains through
  it.
- `python3`, which the Makefile uses to clone directory trees and which
  `make check` uses for two of its checks. The Command Line Tools provide one.
- [llvm-mingw](https://github.com/mstorsjo/llvm-mingw) 20260826 or newer,
  the CRT, import libraries and headers of every PE build, and `llvm-rc`,
  which compiles the version resource of `d3d9.dll` and `d3d8.dll`. `LLVM_MINGW`
  names the install. Its `aarch64-w64-mingw32` sysroot carries the ARM64 and
  ARM64EC halves the ARM64X build links together; an older release keeps
  ARM64EC in a sysroot of its own, which the link does not read.
- The ARM64X build's linker: LLD 23 or newer as `lld-link`, such as
  llvm-mingw's own `bin/lld-link` (release 20261117 carries LLD 23.1.6, and
  CI links with it) or Homebrew's (`brew install lld`). `ARM64X_LLD` names
  it. An older LLD
    links an ARM64X image whose x64 view runs the ARM64 view's TLS
    callbacks.

The Makefile knows one Wine, the one `WINE_SDK` names. It serves as both the
Wine every Wine leg runs under and the SDK every PE build reads: a tree
holding `bin/wine`, `bin/winebuild`, `bin/wineserver` and a `lib/wine` that
carries Wine's link archives for each PE architecture the builds link
against. It is the arm64 Wine of a [Mach9](https://github.com/athei/mach9)
release, whose `lib/wine` holds `aarch64-unix`. It also carries the mtld3d
tree `lib/wine/d3d9/mtld3d` with the compatdb.so that loads it, and the ARM64X
link archives. The i686 and ARM64X builds take `winebuild` and their link
archives from it, and an x64 game loads the ARM64X build. An x86_64 Wine,
whose `lib/wine` holds `x86_64-unix`, cannot run the ARM64X build, and the
Makefile refuses it with a message that says so.

A target that builds, lints or documents for a PE target first checks that
the Wine holds what it needs and stops naming what is missing; a runtime-only
Wine is refused.

The targets that run Wine in a test prefix (`make test`, its e2e legs, the
conformance legs, the benchmarks and `clock-measure`) also refuse a Wine
before Mach9 v0.8.0, with one line naming the tree, before anything is built
or cloned: the Makefile checks while it parses, so a dry run (`make -n`)
stops there too. This check runs only in the top-level make (`MAKELEVEL` 0);
a make started by another make is refused later by `configure-test-prefix`,
after its build. A `WINE_SDK` that is missing or incomplete is named by the
check above instead. These targets rely on compatdb's built-in
`emulate_modeset` rule to keep their mode-sets off the display, and the
Makefile tells such a Wine by whether its `lib/wine/aarch64-unix/compatdb.so`
knows that key. Mach9 v0.7.0 does not, and CrossOver's Wine has no
compatdb.so; running mtld3d under CrossOver Preview as `INSTALL.md` describes
is not affected.

No Wine has to be installed for this: `WINE_SDK` defaults to the arm64 Wine
of the Mach9 release the Makefile pins (`WINE_RELEASE`). When it is unset or
empty and the make needs it, the Makefile downloads that release's
`wine-<tag>-macos-arm64-dev.tar.xz`, the asset that carries the link archives
and the tests beside the runtime, with `curl`, before it reads anything else,
and unpacks its `wine/` into
`mtld3d-mach9/<tag>` in the directory the repository's worktrees share
(`git rev-parse --git-common-dir`), where git does not see it and `make
clean` does not remove it. That happens once per tag: the first fetch prints
one `==>` line naming the asset and the directory, and later runs find the
tree and print nothing. A failed download, or an asset without the tools, the
mtld3d tree or the tests, stops the run with a message naming the asset, and
keeps nothing. A `WINE_SDK` from the environment or the command line always
wins and is used as it is. A make naming only targets that read nothing in
it runs with it unset and fetches nothing
([Which target reads which path](#which-target-reads-which-path)). Under CI
(`CI` set) the Makefile fetches nothing and stops instead, naming the
`prepare` and `runner` actions, which set `WINE_SDK` to the release they
download into CI's cache. `mtld3d-wine-tests/<tag>` in the same directory,
the tests-only cache of earlier checkouts, is no longer read and can be
deleted.

With `WINE_SDK` unset, `make install` and the Wine legs install into that
fetched tree or a clone of it, and `make install` also into
`WINE_INSTALL_DIR` when that is set. To deploy into the Wine you play from,
name it in `WINE_INSTALL_DIR` ([Install](#install)).

The variables of the earlier two-Wine layout, `WINE_X86_64`, `WINE_ARM64`
and `WINE_SDK_ARM64X`, and its switches `EC` and `ARM64` stop the run with a
message naming `WINE_SDK` when one of them is in the environment or on the
command line.

The versions CI pins (the stable Rust toolchain, nextest and llvm-mingw) are
in the `env` block of [`ci.yml`](../.github/workflows/ci.yml). The nightly
that runs rustfmt (`RUST_NIGHTLY`) and the Mach9 release whose arm64 Wine
xcode-27 runs and whose tests every conformance leg runs (`WINE_RELEASE`,
v0.9.2, which needs macOS 27) are pinned in the Makefile for local runs and
CI alike, and the macOS deployment target, 26.0, is in
[`unix/.cargo/config.toml`](../unix/.cargo/config.toml). Users need macOS
26.4 or later, the floor of Mach9 v0.4.0 and CrossOver Preview. The native
`libd3d9.dylib` takes the same 26.0 from
[`windows/.cargo/config.toml`](../windows/.cargo/config.toml), its compile
and its link alike.

## Setup

`make setup` bootstraps a machine once: the Rust toolchains (stable and
the pinned nightly) and targets (among them `aarch64-pc-windows-msvc` and
`arm64ec-pc-windows-msvc`, the two halves of the ARM64X build), the PE
linker symlinks, nextest, cargo-edit, and the arm64 Wine of the pinned Mach9
release (`setup-wine`, the fetch described above, which the first make that
needs the tree runs too). `setup-wine` fetches it whatever `WINE_SDK` names,
since the conformance legs run its tests either way. `make setup` installs
neither llvm-mingw nor LLD. Each piece is also a `setup-*` target of its own.

## Build

`make` builds every binary that ships:

- `d3d9.dll`, `d3d8.dll` and `mtld3d.dll` for i686, under
  `windows/target/i686-pc-windows-msvc/<profile>/`
- `d3d9.dll` and `mtld3d.dll` as ARM64X images, under
  `windows/target/arm64x/<profile>/`: one image with an ARM64EC half, which
  an x64 game runs as native code instead of translating it, and an ARM64
  half for arm64 processes. Rust has no ARM64X target, so each crate is built
  once per half as a static library and the Makefile links both into one
  image (`windows-arm64x`, which says what that takes).
- `mtld3d.so` for the arm64 host, under
  `unix/target/aarch64-apple-darwin/<profile>/`, with its `.dSYM`

Every `d3d9.dll` and `d3d8.dll` carries a version resource
([`windows/version.rc`](../windows/version.rc)) with the file version Wine's
own d3d9 and d3d8 carry, 5.3.1.904, for programs that read the DirectX
version from the file. The build fails when a linked one lacks it
(`D3D_VERSION_GATE`), and `make bundle` checks each copy it packs.

The profile is `release` by default. `PROD=1` selects `production`, the
profile that ships, with fat LTO and no debug assertions. That covers the C
and C++ the build scripts compile too: under `PROD=1` the Makefile passes
`-DNDEBUG` to every C and C++ object of both workspaces, among them snmalloc,
which the PE DLLs and `mtld3d.so` both use as their allocator. Every
production install and `make bundle` then run `production-assert-gate` on the
binaries they ship, which fails the build if one still carries a C or C++
assertion path; `make PROD=1 production-assert-gate` runs it on its own.
[`CONVENTIONS.md`](CONVENTIONS.md#production-carries-no-debug-assertions)
has the rule. Build production through make: a plain
`cargo build --profile production` gets no `NDEBUG`. `PERF`, `FP` and
`CRUMB` add perf telemetry, frame pointers and a breadcrumb ring for
debugging heap corruption; the Makefile says what each one does, and
[`ARCHITECTURE.md`](ARCHITECTURE.md#debugging-heap-corruption--mtld3d_crumb1-mmap-breadcrumb)
describes the breadcrumb ring.

## Instruction-set baselines

The i686 DLLs are guest code, which the arm64 Wine's x86 translator (FEX)
runs. The ARM64X build is native code and has no such baseline.
[`windows/.cargo/config.toml`](../windows/.cargo/config.toml) sets the x86
targets' CPU baseline, for the Rust and for the C and C++ that build scripts
compile. Neither goes past SSE4.2 or uses BMI; the comments there say why.

The i686 build targets `pentium4`, plain SSE2. The baseline was measured
under Rosetta, where against `nehalem` it took 9 to 15 % less time per call
for the state setters, the shader-constant uploads and a vertex-buffer lock
with World of Warcraft 1.12 and 3.3.5a. Under FEX it costs about 7 % on a
clean draw and 2 to 3 % on a frame against `nehalem`; it is to be measured
again under FEX.

The x86_64 target, which builds only the x64 end-to-end test executables,
targets `x86-64-v2`.

## Install

`make install` puts the build into the Wine `WINE_SDK` names and into
`WINE_INSTALL_DIR` when that is set, a game's Wine tree, which has to be an
arm64 Wine too; a `WINE_INSTALL_DIR` naming `WINE_SDK` itself is written
once. `d3d9.dll` gets Wine's builtin signature there, so it replaces Wine's
own d3d9 for that tree. The build goes into the Wine's mtld3d subtree
(`lib/wine/d3d9/mtld3d`), with markers in the default directories. With
`WINE_SDK` unset, the Wine it names is the fetched release tree
([Prerequisites](#prerequisites)), which no game runs from: a game's Wine
gets the build only when `WINE_INSTALL_DIR` names it. The install leaves that
tree's tests and tools as they are, so it is never fetched again. In a Mach9
tree from v0.8.0 on, `lib` leads into `wine.app`, so the install breaks that
bundle's seal; Wine still starts, since the kernel checks the signature of
each Mach-O file, not the bundle's.

The i686 build's `d3d8.dll` goes where the Wine keeps Direct3D 8. A Mach9
from v0.7.0 on has the `d3d8` family, `lib/wine/d3d8`, with a tree per
implementation; `make install` puts `d3d8.dll` into its mtld3d tree,
`lib/wine/d3d8/mtld3d/i386-windows`, signed, and stamps its i386 marker in
the default directory as the Mach9 bundle does. A Mach9 from v0.9.0 on gives
every 32-bit process that tree through a built-in compatdb rule; v0.7.0 up to
v0.8.1 give it only under a rule that sets `d3d8=mtld3d`, and Wine's d3d8 is
their default. All of them give it only beside mtld3d's d3d9. A Wine without
the family, such as an older Mach9, or a family without the mtld3d tree, gets
no `d3d8.dll`, with one line saying why: a Wine without the family searches
the d3d9 subtree for `d3d8.dll` too, so a copy there would switch every
32-bit D3D8 game from Wine's d3d8 to this one. Either way the install removes
a `d3d8.dll` an earlier install left in the d3d9 subtree. Every install
follows these rules, a test leg's included.

Under a `WINE_SDK` with the family the Makefile exports `WINE_COMPATDB` to
every Wine it starts, with the rule `exe=*;d3d8=mtld3d` as its first line, so
the tests load `d3d8.dll` from the d3d8 tree. Only a Mach9 before v0.9.0
needs the rule, and `WINE_SDK` can name one. A `WINE_COMPATDB` the caller
sets follows on the next lines; compatdb lets a later rule win, so
`WINE_COMPATDB='exe=*;d3d9=wined3d' make conformance-i686` still applies.

Each Wine gets the i686 build in `i386-windows`, the ARM64X build in
`aarch64-windows`, from where an arm64 Wine loads the builtins of an x64
process, and the arm64 `mtld3d.so` in `aarch64-unix`. The install writes
only into directories the Wine already has and fails on a missing one rather
than creating it. The Wine has to be a Mach9 arm64 bundle, whose compatdb.so
loads mtld3d from its subtree; an x86_64 Wine fails the install with a
message that names it as one.

Wine only loads a builtin whose name has a marker in the prefix, and
`wineboot` writes the markers when it creates a prefix. So a build installed
for the first time reaches prefixes created after the install, or an existing
prefix after `wineboot -u`. [`INSTALL.md`](../INSTALL.md) explains the
mechanism.

## Gates and tests

`make check` is the lint and documentation gate, and `make test` runs the
unit tests and the end-to-end suite; both are green before every commit.
[`CONTRIBUTING.md`](../CONTRIBUTING.md#the-gates) lists what each one runs.
`make check` lints both PE builds, the two halves of the ARM64X one and the
x64 end-to-end tests included. Each of its legs is a target of its own: the
clippy legs `clippy-pe-i686`, `clippy-pe-arm64x`, `clippy-host` (this
machine's arch: `mtld3d-core`'s tests and the unix workspace) and
`clippy-native-d3d`, and the doc legs `doc-windows`, `doc-unix` and
`doc-native-d3d`.

The unit tests run under nextest, each test in a process of its own and
several at once. `unix/.config/nextest.toml` runs the shared-texture tests
(`metal::shared_texture`) one at a time: on the paravirtual Metal device of
the hosted runners, a texture opened over a shared texture's Mach port can
come back over other, zeroed storage while another process opens and
releases shared textures. The tests of `encoder::destroyer` take turns too,
since the largest creates 45000 buffers, and two processes with many buffers at
once can deadlock the kernel driver of that device (#1484).

Each workspace's `.config/nextest.toml` also sets a per-test limit, so a
plain `cargo nextest run` gets it as well as `make test-unit`. A test still
running after 60 s prints a `SLOW` line. At 180 s nextest prints
`TERMINATING` and sends SIGTERM to the test's process group, then SIGKILL
after the default 10 s grace period if it is still running, so a test that
ignores SIGTERM ends at about 190 s. It then prints `TIMEOUT` with the test's
name and counts it as failed. The run starts no new tests, lets the running
ones finish and fails, so a test that never returns ends the leg within
minutes instead of at the CI job's time limit. A process stuck in the kernel
driver may outlive SIGKILL, and then the job's limit ends the leg. The slowest
unit test takes a few seconds on a hosted runner.

Two more targets run unit tests that `make test-unit` leaves out. `make
test-unit-random` draws random shaders built from AIR and compares them with an
interpreter of the D3D9 bytecode. It takes its seeds from the date, needs
several minutes and prints a failing seed with the call that repeats it. `make
test-unit-faults` reports which faults of Apple's shader compiler this macOS
has. `air-weekly.yml` runs both once a week.

The three together check the AIR emitter on a Mac with another chip or macOS.
They need rustup, Xcode's command line tools and this checkout, no Wine and no
llvm-mingw:

```
make setup-rust setup-nextest
make -k test-unit test-unit-random test-unit-faults > air-check.txt 2>&1
```

Send `air-check.txt` with the output of `sw_vers` and of
`sysctl -n machdep.cpu.brand_string`. `-k` runs the later targets after a
failed one; `test-unit` itself starts no new tests after its first failure.

`make test` runs the end-to-end suite four times: once against the native
build, without Wine (`test-e2e-native-d3d`, below), and three times under
`WINE_SDK`, each leg named after its test binaries. `test-e2e-i686`
runs the 32-bit suite against the i686 build, and `test-e2e-x86_64` the x64
suite against the ARM64X build, whose ARM64EC half its processes run. Both
install into the one tree and share one prefix, since the two builds go into
different directories. The third leg, `test-e2e-arm64`, runs the suite built
for `aarch64-pc-windows-msvc`, native ARM64 processes, against the ARM64X
build's ARM64 half, which the arm64 Wine's compatdb gives them in the
athei/wine-build tag arm64-11.19-2 or any later Mach9 release. A native ARM64
process loads a builtin only behind a hybrid placeholder in the prefix's
`system32`, and a prefix made before an install stamped hybrid ones keeps the
AMD64 copies it took then, so this leg installs into a private clone of
`WINE_SDK` with a prefix created after the install, and never writes into
`WINE_SDK` itself. Its test binaries link like the x86 legs', against
llvm-mingw's CRT.

The D3D8 tests of the 32-bit legs, and the d3d8 subtests of the i686
conformance leg, need a `WINE_SDK` with the `d3d8` family and its mtld3d
tree ([Install](#install)), which every Mach9 the legs accept (v0.8.0 or
later, [Prerequisites](#prerequisites)) has. In a tree without it the
install leaves `d3d8.dll` out, and those tests fail, the end-to-end ones with
`this is not the layer's d3d8.dll`.

`make check` also lints and unit-tests a `PERF=1` build, the only build of a
gate that compiles the perf telemetry and its tests. It goes into `target/perf`
of each workspace rather than into the default target directory, since every
crate whose build script reads the setting rebuilds whenever it changes. The
first `make check` in a checkout builds it from scratch, which takes a few
minutes and about 5.6 GB of disk (3.3 GB under `windows`, 2.3 GB under
`unix`). The Makefile says which legs it runs beside `clippy-perf`.

`make native-d3d` builds `d3d9`, the `d3d8` frontend it links on a
non-Windows target, and the unix side into one `libd3d9.dylib` for a macOS
host, without Wine, in `windows/target/native`; [Which target reads which
path](#which-target-reads-which-path) says when it runs without `WINE_SDK`.
`MTLD3D_NATIVE_D3D=1` sets the `cfg(native_d3d)` that selects the unix side's
native host; a non-Windows `d3d9` without it fails to build. `d3d9` is built
as a static library and linked by the Makefile with `Direct3DCreate9`,
`Direct3DCreate9Ex`, `Direct3DCreate8`, `mtld3d_set_lock_memory_source` and
`mtld3d_set_max_fps` as its only exports ([`NATIVE.md`](../NATIVE.md)), and
the build fails, naming the symbol, when the dylib's export trie holds any other
(`NATIVE_EXPORT_GATE`).
The end-to-end suite's `e2e` binary also builds for macOS, with the
native-only tests of its `native/` tree
([`windows/tests/COVERAGE.md`](../windows/tests/COVERAGE.md)), and opens the
dylib from beside itself. `make test-e2e-native-d3d` builds both, clones them
into `windows/target/native/e2e-leg/` and runs the binary there through the
e2e runner (`--native`), with the Wine legs' configuration, `log.dir` as a
host path, and their `JOBS`, `TIMEOUT`, `FAIL_FAST`, `FILTER`, `SCALE`,
`SHADER_LANGUAGE`, `SYSTEM_STACKS` and `LOG_DIR`. It installs nothing, so `ISOLATED=1` changes nothing it runs;
without `WINE_SDK` the Makefile refuses `ISOLATED=1`, which has nothing to
clone. By hand the binary is `cd windows && MTLD3D_NATIVE_D3D=1
CARGO_TARGET_DIR=target/native cargo test --no-run -p mtld3d-tests --test e2e
--target aarch64-apple-darwin`, whose JSON names the one `e2e-<hash>`
executable; copy it and `libd3d9.dylib` into one directory and run it there.
The leg's known failures, and the rule for them, are in
`windows/tests/known-failures/native-d3d.txt`. `docs/STATUS.md` lists what the
build does not cover. `make bundle-native-d3d` packs the native build's two
release archives, described under [Release bundle](#release-bundle).

The test legs run with Apple's Metal validation layer on and the Metal HUD
off; the Makefile says why beside `MTL_HUD_ENABLED`. Setting
`MTL_HUD_ENABLED=1` on the command line or in the environment turns the HUD
on for the end-to-end suite, to watch a run. The conformance runner keeps it
off for its test processes either way.

`SHADER_LANGUAGE=<msl|air>` runs the test legs at that `shader.language`, so
`make test SHADER_LANGUAGE=air` is the end-to-end suite with every shader
built from AIR, and `make conformance SHADER_LANGUAGE=air` holds the same
language to the conformance baseline. Unset leaves the layer's default. Any
other value stops the make before it builds anything, and so does the variable
on a `conformance-baseline*` target.

Every test leg installs into the shared Wine tree first, so two checkouts
testing at once overwrite each other's builds. `ISOLATED=1` avoids that: it
clones `WINE_SDK` and the prefix into `.wine-isolated/` inside the checkout
once and runs everything against the clones.

`make stage` packs what a test machine needs into
`windows/target/mtld3d-stage.tar`, and `STAGE=<dir>` points the install,
end-to-end and conformance targets at an unpacked stage instead of a build.
It runs two halves that share `windows/target/stage` and hold disjoint
directories of it, so two machines can build them and one directory unpacks
both tars: `make stage-build` packs the i686 and ARM64X builds, the arm64
`mtld3d.so` and the end-to-end and conformance runners into
`mtld3d-stage-build.tar`, and `make stage-tests` the end-to-end test
binaries of every PE leg and, in `native-d3d/`, the native `libd3d9.dylib`
with its `.dSYM` and the macOS test binary beside it into
`mtld3d-stage-tests.tar`. Of the layer, `stage-tests` builds the native
dylib alone, in the profile `stage-build` builds the PE DLLs in.

`make conformance` runs Wine's own d3d9 test suite against the installed
builds and compares the failures per site against a baseline: the i386
`d3d9_test.exe` against the i686 build (`conformance-i686`) and the x86_64
one against the ARM64X build (`conformance-x86_64`). Both legs run one build
of those tests, the one the Mach9 release `WINE_RELEASE` pins publishes in
its `lib/wine/tests`: the baseline names each failing site by its
`file:line`, which moves between Wine versions. `WINE_TESTS` names that
directory. Its `{i386,x86_64}-windows/d3d9_test.exe` are the two binaries.
The unscaled i686 leg also runs `i386-windows/d3d8_test.exe`'s `device`,
`visual` and `stateblock` subtests against `d3d8.dll` (the runner's
`--exe8`), whose sites the baseline names under `d3d8/`; `d3d8.dll` is built
for i686 alone, so the x86_64 legs run none, and it draws through the D3D9
device, whose scaled leg already covers the scaled coordinate space, so the
scaled legs run none either. The runner runs those subtests with Wine's
`+loaddll` trace and refuses one whose process loaded no `mtld3d.dll` beside
`d3d8.dll`: that process ran Wine's own d3d8, as one does under a Wine
without the `d3d8` family's mtld3d tree, or under a Mach9 before v0.9.0
without the `d3d8=mtld3d` rule the Makefile exports ([Install](#install)).

Unless `WINE_TESTS` is given, the legs run the `lib/wine/tests` of the
pinned release's tree in `mtld3d-mach9/<tag>`, and every conformance target
first runs `make wine-tests`, which fetches that tree as
[Prerequisites](#prerequisites) describes when it is not in place yet,
whatever Wine `WINE_SDK` names. So the release is downloaded and kept once,
whether it serves as `WINE_SDK` too or not. The tree is kept only when its
tests hold both binaries and a `VERSION`, so a failed download leaves nothing
behind. Under `ISOLATED=1` the legs run a clone of the tests in
`.wine-isolated/tests/<tag>`, since the layer writes its log beside the test
binary. So a `WINE_SDK` newer than the pin does not change what the legs
compare. CI runs the tests of the release it unpacks as its `WINE_SDK`,
which is the pinned one, and downloads nothing twice.

The baseline's header names the Wine version those tests were built from,
and the conformance targets tell the runner that version: the first line of
`$WINE_TESTS/VERSION`, which the release writes beside the tests in
arm64-11.19-2 or any later Mach9 release (the `wine --version` string of
their build), else the `wine --version` of the Wine tree `WINE_TESTS` lies
in when that tree has a runnable `bin/wine`, as `$WINE_SDK/lib/wine/tests`
does. A gating run of tests of another version stops before its first
subtest, naming both versions and `WINE_RELEASE`; `make conformance-baseline`
takes any tests and writes their version into the header. Tests with neither
have no known version: the run skips the comparison with the header and a
re-record keeps it. A tag and a version are two names for one build, so
moving `WINE_RELEASE` goes with a re-record in the same change, as the
Makefile's comment on it says.

[`CONTRIBUTING.md`](../CONTRIBUTING.md#reading-a-test-run) explains how to
read a test run, and
[`CONFORMANCE.md`](../unix/conformance/CONFORMANCE.md) explains the
conformance suite and its baseline.

## arm64 Wine

Mach9's arm64 Wine runs x86 programs through FEX. It keeps mtld3d in
`lib/wine/d3d9/mtld3d`, and its compatdb.so prepends that tree to the builtin
search of every x86 process and, in arm64-11.19-2 or any later Mach9
release, of every native ARM64 one, mtld3d being its d3d9 default for them.
An x64 program runs there as an ARM64EC process, which loads its builtins
from `aarch64-windows`, so the 64-bit modules sit in the tree's
`aarch64-windows` whatever their machine. The placeholders `make install`
stamps for them in the default `lib/wine/aarch64-windows` follow the rule the
Mach9 bundle stamps its own by: hybrid ones (`winebuild -marm64x`, an ARM64
placeholder with ARM64EC metadata) when every d3d9 tree that has the DLL
holds an ARM64X build of it, as after an install of the ARM64X build, and
AMD64 ones otherwise, as when another d3d9 tree holds an x86_64 build of it.
A hybrid one also takes a winebuild that writes the ARM64EC metadata into
it, which the release's does in arm64-11.19-2 or any later Mach9 release; an
older one writes a plain ARM64 placeholder an x64 process refuses, and the
install fails naming it before it changes anything in the Wine. An x64
process accepts both kinds; a native ARM64 one loads a name only behind a
hybrid placeholder. A prefix copies the placeholders when it is created and
takes a changed one on its next `wineboot -u`. A runtime-only arm64 Wine
without that tree, such as CrossOver Preview's, is refused; `INSTALL.md`
installs the release bundle into one. The tree of the pinned Mach9 release,
which the Makefile fetches as the default `WINE_SDK`, is such a Wine, with
the link archives the builds take.

Under that Wine the PE side of a 32-bit game runs translated, while the
ARM64X build's ARM64EC half runs as native code, and everything in
`mtld3d.so`, the encoder, submit, presenter and compile threads included,
runs as native arm64 code.

### Which target reads which path

Of these paths `WINE_SDK` and `WINE_TESTS` have defaults, both out of the
tree of the release `WINE_RELEASE` pins; the others have none. Each comes
from the environment or the command line, and a target that needs one fails
naming it when it is unset or points at the wrong thing.

- `WINE_SDK` is read by every target but those that read nothing in it
  (`WINE_FREE_GOALS` in the Makefile): the native build's five,
  `native-d3d`, `clippy-native-d3d`, `doc-native-d3d`, `test-e2e-native-d3d`
  and `bundle-native-d3d`, and `fmt`, `fmt-check`, `audit`, `clean`,
  `clean-isolated`, `clean-isolated-orphans`, `clean-bench-ab`,
  `upgrade`, `upgrade-incompat`, `setup` and its `setup-*` pieces, `fetch`,
  `test-isolation`, `test-e2e-discovery`, `test-clock-measure`,
  `test-notproton`, `clock-measure-report` and the unit tests,
  `test-unit`, `test-unit-perf`, `test-unit-random` and `test-unit-faults`.
  A make naming only those runs with it unset and fetches nothing; a make
  naming any other goal, or none, takes the fetched tree when it is unset, and
  under CI stops ([Prerequisites](#prerequisites)). The PE builds, lints and docs take
  `winebuild` and the link archives from it, and `make install` and every
  Wine test, conformance and benchmark leg install into it or into a clone of
  it and run under it.
- `WINE_TESTS` is read by the conformance targets: the `lib/wine/tests` of
  the Mach9 release, whose `d3d9_test.exe` binaries every leg runs, with
  the i386 `d3d8_test.exe` on the i686 leg. Unless
  it is given, the tests in the tree of the release `WINE_RELEASE` pins,
  which `make wine-tests` fetches ([Gates and tests](#gates-and-tests)).
- `LLVM_MINGW` is read by every target that builds, lints or documents for
  a PE target, `make stage-tests` included, and `ARM64X_LLD` by the ARM64X
  build, which `make`, `make bundle`, `make stage`, `make stage-build` and
  every target that installs the ARM64X build run. The native build's
  targets read neither: they build for this machine's arch.
- `WINE_INSTALL_DIR`, optional, is read by `make install` and by every leg
  that installs into `WINE_SDK`.

The Makefile header describes each path.

### Cargo outside the Makefile

A `cargo check`, `clippy` or `build` for a PE target in `windows/`,
rust-analyzer's included, needs the environment the Makefile exports for it,
since `windows/.cargo/config.toml` cannot name a path into the llvm-mingw
install:

- `WINE_SDK`, which the shim's build script reads. The Makefile's default is
  `mtld3d-mach9/<tag>` in the directory `git rev-parse --path-format=absolute
  --git-common-dir` prints, `<tag>` being `WINE_RELEASE`; `make setup-wine`
  fetches it.
- `LLVM_MINGW`, which the end-to-end tests' build script reads.
- `CC_<target>` and `CXX_<target>`, with the target's dashes as underscores
  (`CC_i686_pc_windows_msvc`), naming `$LLVM_MINGW/bin/clang` and
  `$LLVM_MINGW/bin/clang++`, for each of `i686-pc-windows-msvc`,
  `x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc` and
  `arm64ec-pc-windows-msvc`. Without them the build scripts of snmalloc-sys
  and zstd-sys compile with the system's clang, which has no MinGW headers.
- `CXXFLAGS_arm64ec_pc_windows_msvc` set to
  `-include <checkout>/windows/snmalloc_arm64ec.h`, for
  `arm64ec-pc-windows-msvc`.

The DLLs themselves are linked only by the Makefile (`windows-i686`,
`windows-arm64x`). An example of the end-to-end test crate, such as the
visible probes `windows/tests/COVERAGE.md` describes, builds with
`make e2e-example EXAMPLE=<name>`.

## Benchmarks

`make bench` runs the synthetic benchmarks once against this checkout.
`make bench-ab BASE=<ref>` builds `BASE` and this checkout and runs the
benchmarks against both in one Wine tree and prefix, each leg loading its
own build, in alternating rounds, after one unmeasured round
of both that the comparison leaves out, which is how a change is checked
for a slowdown. Both measure the i686 build by default and the ARM64X build,
under the x86_64 benchmark binary, with `ARCH=x86_64`. Both build the
production profile, and `bench-ab` adds the perf telemetry.
[`CONTRIBUTING.md`](../CONTRIBUTING.md#benchmarks) explains how to run them
and how to read the results.

## Present clock

`make clock-measure` measures the opt-in present clock (`present.clock`) on
the screen: how long a clocked frame takes from its tick to the display, and
how many frames the clock drops or the display repeats. `make
clock-measure-ab BASE=<ref>` measures `BASE` and this checkout the same way,
in one Wine tree as `bench-ab` does, the leg that goes first alternating from
case to case. This is how a change to the clock or the presenter is compared
against main:

```sh
make clock-measure ISOLATED=1           # the default cases, this checkout
make clock-measure-ab BASE=origin/main  # this checkout against main
make clock-measure-ab BASE=origin/main \
    CLOCK_CASES='full_120hz long_120hz' CLOCK_ROUNDS=2
make clock-measure-report CLOCK_DIR=<run directory>  # the table again
```

Each case is one run of the probe `windows/tests/examples/clock_measure.rs`:
a visible window, fullscreen or windowed, presenting under one
`present.clock` rate for a 15 s warm-up and then a measured span. `CASES` in
that file lists the cases; a name says the mode and the rate
(`full_59_94hz` is fullscreen at 59.94 Hz). A one-minute case takes about
90 s with the Wine session's start and the wait for an idle machine, and
`long_120hz` about 3.5 minutes, so the default cases take about 14 minutes
a leg: `clock-measure-ab` runs about 28 minutes after its two production
builds. The run's directory, under `.codex/evidence/clock-measure` in the
main checkout, holds a directory per run with the layer's log and
`summary.txt`, and `report.md` with one row per run:

| Column | What it is |
| --- | --- |
| panel Hz | the display's rate at the first measured frame, from the last `display at <N> Hz` log line before it |
| Present ppm | how far the rate `Present` returned at lies from the clock's rate |
| frames not shown/min | clocked frames the display never showed, by outcome: each `drop-*` outcome the layer traced, `shown-unpresented` (shown, no `presented:` line), `released-only` (released, no outcome) |
| empty refreshes/min | refreshes that showed no new frame; only for a clock at or above the panel's rate |
| off-pattern/min | screen intervals other than the one or two refresh counts the clock's period lies between |
| tick-to-screen ms | p50, p99 and max of a frame's display time less its clock tick |
| display events | intervals of 1.5 frames or more, warm-up included; per event, whether tick-to-screen came back to within 1 ms of its level before it, and how long that took |
| errors | why a run does not count (below) |

A clock below the panel's rate should drop nothing and show each frame for
one of the two whole refresh counts its period lies between; above it, the
expected drops per minute are the difference of the two rates times 60.

The measurement needs the screen to itself. A run counts only when:

- the machine was idle before it: no process used more than a quarter of a
  core over half a second, three samples in a row, within two minutes (a
  timeout stops the batch);
- the Wine window stayed frontmost. The driver keeps it there through
  System Events, so the terminal running make needs the Automation
  permission for System Events (System Settings, Privacy & Security,
  Automation); without it the driver stops before the first case;
- the layer it loaded carries its leg's stamp, every run of a leg loaded one
  `mtld3d.so` image, and the two legs loaded two, except in an A/A run;
- no Wine process crashed: its output (`wine.txt`) has no `Unhandled
  exception` or `Unhandled page fault` line and no process named `winedbg`
  or `winedbg.exe` ran when it ended. A crash also stops the batch;
- the main display was back in the mode the batch started in within 10 s of
  the run's Wine session ending, as CoreGraphics reports it (the report's
  header names that mode). A display left in another mode also stops the
  batch, since every later run would measure that mode. Under
  `CLOCK_MODESET=1` so does a display whose mode CoreGraphics stopped
  reporting; without it such a display counts as back. What `wineserver -k`
  and `-w` said when they ended the session, and their exit codes, are in
  the run's `wineserver.txt`;
- under `CLOCK_MODESET=1`, compatdb said in `wine.txt` that it applied the
  rule below: a line ending in `emulate_modeset = false, WINE_COMPATDB line
  <n>`. The same line followed by `ntdll lacks set_compat_emulate_modeset,
  ignored` does not count;
- under `CLOCK_MODESET=1`, a case that asks for a rate (`mode Some(<hz>)` in
  `meta.txt`) measured that mode: the rate in force at the first measured
  frame lies at or above the requested whole rate and below the next one,
  since Wine cuts a mode's rate to whole hertz both when it lists the mode
  and when it matches a request (59 takes the 59.94 Hz mode), the display
  logged no other rate before the last measured frame, and the layer did
  not log that the mode set was refused (`user32 lists no such rate at this
  size` or `ChangeDisplaySettingsW(...) failed`). The report checks these
  against the logs again, `make clock-measure-report` included.

The driver keeps the display awake (`caffeinate -d`) while it runs. On a
MacBook with a ProMotion panel the display runs at 120 Hz and lowers its
rate when frames come slower, so a clock below 120 Hz goes through that
adaptive path and measures differently than on a fixed-rate external
display; compare legs on the same display only.

`CLOCK_MODESET=1` measures fixed display rates on such a panel, which lists
fixed modes at 60, 59.94, 50 and 48 Hz. The test prefix keeps mode-sets
virtual through compatdb's built-in `emulate_modeset` rule (Mach9 v0.8.0 and
later), so a fullscreen case that asks for 60 Hz otherwise runs on the
panel's 120 Hz. With `CLOCK_MODESET=1` the driver adds the rule
`exe=*;emulate_modeset=false` after the `WINE_COMPATDB` rules of every Wine
process it starts, and each run starts a Wine session of its own, so the
session's desktop builds the display's own mode list and the mode-set
switches the panel to the case's rate. The default cases are then the
fixed-rate ones (`CLOCK_MODESET_CASES` in the Makefile): `full50_*`,
`full59_*` and `full60_*` ask for 50, 59 (Wine's name for the 59.94 Hz mode)
and 60 Hz, each with a clock at the rate and about a thousandth below and
above it. The layer logs `display at <N> Hz` at attach and again whenever
the display under the window changes its rate, the restore at device
release included, so `panel Hz` shows the rate in force at the first
measured frame: a mode set that took shows the rate it switched to, and one
that did not take shows the panel's own rate and fails the run (above). A
batch whose display mode CoreGraphics does not report at its start stops
before the first run, since no run could be held to restoring it. `make
test` keeps the built-in rule.

```sh
make clock-measure ISOLATED=1 CLOCK_MODESET=1
make clock-measure-ab BASE=origin/main CLOCK_MODESET=1 CLOCK_CASES='full60_60hz full59_60hz'
```

## Release bundle

`make bundle` builds the production profile and packs three archives into
`windows/target/`: `mtld3d.tar.xz`, the bundle users install,
`mtld3d-notproton.tar.xz`, the same binaries as a plugin for NotProton, and
`mtld3d-debug.tar.xz`, the symbols for them. The bundle carries
the i686 pair and the i686 `d3d8.dll` in `wine/i386-windows`, the ARM64X
pair in `wine/aarch64-windows`, the arm64 `mtld3d.so` in `wine/aarch64-unix`,
the unmarked `d3d9.dll` of both PE builds and the unmarked i686 `d3d8.dll`
under `native/`, and the 32-bit and hybrid prefix markers;
[`INSTALL.md`](../INSTALL.md) says which goes where.
After it, `make -o windows-i686 -o unix-arm64 test-e2e-i686 PROD=1` runs
the i686 leg against the binaries it packed. The `-o` options keep make from
building the i686 pair and `mtld3d.so` again, so the leg tests the files the
bundle holds rather than a second build of them.

`scripts/bundle-notproton.sh` packs the plugin out of the bundle's files and
those of `notproton/`: the plugin and variant definitions NotProton reads,
`update.sh`, which looks for a new release and installs it, and `window.js`,
the window it does that in. The header of `update.sh` describes the layout. An
update of an older release relies on it, so these stay as they are from
release to release:

- the archive's name, and its layout: everything of a version in
  `mtld3d/<version>`, `mtld3d/current`, `plugins/mtld3d.conf`,
  `variants/mtld3d.conf`, and `INSTALL.txt` for people who open the archive,
  and no other file, which the script of v0.21.1 and older releases refuses;
- the files `release_is_whole` in `update.sh` asks for, which for v0.21.1 and
  older releases are `window.js` and all the binaries as well;
- what `archive_is_plugin` in `update.sh` accepts: in `mtld3d/<version>` only
  regular files and folders, with names of `A-Za-z0-9._-` that do not start with
  a dot, of `UNPACKED_MAX_BYTES` at most, and no name that starts with a dot
  anywhere else in the archive;
- the `#@UPDATE@` line of `plugin.conf`, right before the "Updates" row;
- the ids in brackets, by which NotProton keeps a game's settings and its
  copy of the Wine files.

`make test-notproton` runs the update script against a server on the loopback
interface and a stand-in for the window, never against GitHub or an installed
NotProton. `NOTPROTON_ARCHIVE=<archive>` checks that archive as well.

`make bundle-native-d3d` builds the production `libd3d9.dylib` and packs the
native build's pair into `windows/target/`, `mtld3d-native-d3d.tar.xz` and
`mtld3d-native-d3d-debug.tar.xz`, which [`NATIVE.md`](../NATIVE.md), packed
as the first one's `README.md`, describes. `dsymutil` writes the `.dSYM` of
the second from the dylib in the first.

It runs the production assert gate and the build-identity check `make bundle`
runs. `make test-e2e-native-d3d PROD=1` afterwards links the production
dylib again from the same static library, which gives the same bytes (the
Makefile's `native-d3d` says why), and runs the end-to-end suite against it,
cloned beside the test binary.

CI's release jobs, on xcode-27, build the native pair and run that native
leg in one job, and build the Wine bundle against the arm64 Wine and run the
i686 leg against its binaries in another, in parallel. A last job drafts the
release with the five archives only when both legs are green.

Every binary stamps the release it was built from, `git describe --tags
--always --match 'v[0-9]*'` of the checkout (`v0.2.0` on a release tag,
`v0.2.0-3-g119c0db` after it, and the bare short hash, such as `119c0db`, in
a checkout with no such tag in reach, such as a shallow clone), and both
bundle targets check that each binary they pack carries the stamp of this
checkout. The release version lives only in the `vX.Y.Z` tag, so a build
outside a git checkout, such as one from a `git archive` export, stamps
`unknown`. `make bundle` and `make bundle-native-d3d` refuse an `unknown` or
empty stamp while make reads the Makefile, before they build anything, and
accept a bare hash. The release procedure is in
[`CONTRIBUTING.md`](../CONTRIBUTING.md#cutting-a-release).
