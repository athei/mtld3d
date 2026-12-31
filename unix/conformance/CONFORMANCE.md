# d3d9 conformance against Wine's test suite

The de-facto conformance suite for any D3D9 reimplementation is Wine's
`dlls/d3d9/tests/` (there is no public, portable Microsoft D3D9 conformance
kit — the WHQL/HLK tests are driver-certification machinery). Those tests build
into one `d3d9_test.exe` per architecture, with four subtests selected by
source-file stem: `device`, `visual`, `stateblock`, `d3d9ex`.

Because our `d3d9.dll` is installed as a Wine *builtin* (`make install`), running
`d3d9_test.exe` exercises our implementation directly.

`d3d8.dll`, the D3D8 frontend over that `d3d9.dll`, is checked the same way
by Wine's `dlls/d3d8/tests/`, whose `d3d8_test.exe` has three subtests,
`device`, `visual` and `stateblock`. Only the unscaled i686 leg runs them:
`d3d8.dll` is built for i686 alone, and it draws through the D3D9 device,
whose own scaled leg covers the scaled coordinate space. They run against
`d3d8.dll` only when the install put it into the `d3d8` family's mtld3d tree
of a Mach9 v0.7.0 or later. Before v0.9.0, whose built-in rule gives every
32-bit process that tree, the test process also needs the `d3d8=mtld3d` rule
the Makefile exports in `WINE_COMPATDB` (`docs/BUILDING.md`, Install). The
runner refuses a d3d8 subtest whose process loaded no `mtld3d.dll` beside
`d3d8.dll` (Wine's `+loaddll` trace), since that process ran Wine's own d3d8
and its counts say nothing about the layer. Their sites carry a `d3d8/`
prefix (`d3d8/device.c:123`), their baseline entries the subtest names
`d3d8-device`, `d3d8-visual` and `d3d8-stateblock`, and their clusters below
the headings `### d3d8/<file>/<function>`.

## Running

```
make conformance                # diff both legs (i686 and x86_64) vs baseline.txt
make conformance-i686           # one leg, one runner process (what CI runs)
make conformance-x86_64         # the x86_64 binary against the ARM64X build
make conformance-scale          # both legs at render.scale = 0.75
make conformance-scale-i686     # one leg at render.scale = 0.75 (what CI runs)
make conformance-baseline       # re-record the four legs of baseline.txt in turn
make conformance SHADER_LANGUAGE=air   # both legs with the shaders built from AIR
```

A leg is one test binary against one build under the arm64 Wine, and one
variant. The leg is named after its test binary by the runner's `--arch`
label (The legs, below): `i686` or `x86_64`.
The `scale` variant (`--variant scale`) runs the same binary at
`render.scale = 0.75`, so every frame is rasterized on a smaller grid and
read back through the resolve that brings it up to the reported size; its
results record under `[<arch>+scale/<subtest>]` entries of the same
`baseline.txt`, and CI runs it on one arch, like the scaled end-to-end leg.
The sites share the classifications below whatever the leg, since a site's
nature does not depend on the leg that hit it.

`SHADER_LANGUAGE=<msl|air>` runs any of the legs at that `shader.language`
(the runner's `--shader-language`); without it the layer's default holds. The
language is no variant and has no entries of its own: it must not change a
result, so the run compares with the entries of its leg, and a site that reads
another count in one language only is a defect of that language's emitter. CI
runs the `i686` leg in both (`i686-air` with `SHADER_LANGUAGE=air`). No
baseline is recorded under a named language: the `conformance-baseline*`
targets stop on the variable, and the runner refuses `--shader-language` with
`--update-baseline`.

### The legs

The Makefile runs two legs under the arm64 Wine `WINE_SDK` names, both
against the builds `make install` puts there. Both legs run one build of
Wine's d3d9 tests: the `{i386,x86_64}-windows/d3d9_test.exe` of the pinned
Mach9 release (athei/mach9), under the directory `WINE_TESTS` names (The
test binaries, below).

| Target | What it runs | Key |
| --- | --- | --- |
| `conformance-i686` | the i386 binary against the i686 build | `i686` |
| `conformance-x86_64` | the x86_64 binary against the ARM64X build | `x86_64` |

The `-scale` legs and the baseline targets follow the same two
(`conformance-baseline-x86_64`, `conformance-scale-i686` and the like), each
recording under its key's `+scale` form, and `ARCH` takes `i686` or `x86_64`
for `conformance-isolate`.

A key with no entries yet makes its leg's run report every failing site as
new and fail, and the runner says so in one line naming the key and `make
conformance-baseline`. The header's `Wine:` line is one for the file and
names the build of the tests every section was recorded against,
`wine-12.0-rc3-240-gc8d00efb0e`: the version of the Wine the tests were built
from, never of the Wine that runs them. The Makefile tells the runner that
version (`--tests-wine-version`) from the first of these that answers:

1. the first line of `$WINE_TESTS/VERSION`. This file is the contract with
   Mach9: a release that publishes the tests writes it into
   `lib/wine/tests`, holding the `wine --version` string of the build the
   tests came from, so a directory of tests extracted alone still says
   which build it is. The release writes it from arm64-11.19-2 on;
2. the `wine --version` of the Wine tree `WINE_TESTS` lies in
   (`$WINE_TESTS/../../../bin/wine`), when that tree has a runnable
   `bin/wine`, as `WINE_SDK` has when `WINE_TESTS` names its tests;
3. nothing, for tests with neither.

A gating run compares the header with that version before it runs a
subtest, and when they differ it stops there, exit code 2, with a line that
names both versions and the release the Makefile pins (`--tests-release`,
from `WINE_RELEASE`), whose tests the Makefile fetches when `WINE_TESTS` is
not set: every site the other tests moved would otherwise read
as a regression and its old number as a stale pin. `make
conformance-baseline` takes any tests and writes their version into the
header. Two `git describe`
versions that differ only in how long they abbreviate one commit's hash
(git picks the length per repository, so a local build can read
`...-g9c44ed65ef4` where the release reads `...-g9c44ed65ef`) agree. When it
is unknown the run says so in one line and compares nothing, and a re-record
keeps the header as it is. A site the arm64 Wine moves is reclassified only
on the evidence of a recorded run.

Set `MTLD3D_CONFORMANCE_RAW_DIR=<dir>` to also persist each subtest's full raw
output to `<dir>/<leg>-<subtest>.log`. The normal run reduces output to per-site
counts and drops the assertion text; the raw logs keep every
`<file>.c:<line>: Test failed: Got <actual>, expected <expected>` message (plus
the Metal-validation lines), which is what the per-cluster audit below was built
from — the *actual-vs-expected* values distinguish a real defect from an
acceptable `caps` difference. Off unless the variable is set.

The runner reads the test process's stderr as it arrives, and the driver's
GPU-hang line (`kIOAccelCommandBufferCallbackErrorHang`, or the
`...SubmissionsIgnored` line the driver prints for every command buffer it
drops afterwards) stops the subtest at once and ends the leg: exit code 3, no
verdict, no baseline write. Every count after that line is a read off a GPU
that runs nothing, and waiting out the subtest's budget would only make the
same non-verdict cost minutes. A hosted runner's paravirtual GPU has stayed
hung for the rest of the machine's life, so the later subtests would hang
too. The job marks the leg with a `GPU hang` annotation, and the answer is a
re-run of the failed jobs, which lands them on fresh runners; CI does that
once by itself (`CONTRIBUTING.md`, "Pull requests", says when).
A hang on a real GPU is worth a look on its own (a shader that hangs the GPU is
a bug), but the leg has to run again for its counts either way.

A raw log is stdout followed by stderr, and ends with how the process ended:
`[conformance] subtest exited: code N` or `signal N` (a number, never a name,
so a fault the process survived cannot read as a crash to the scanner), or the
`TIMED OUT` line when the runner killed it. A process the runner kills for its
budget is sampled first (`sample <pid> 2`, every thread's stack), and so is the
wineserver serving its prefix, the process it may be waiting on: the samples
are kept beside the raw log as `<leg>-<subtest>.sample.txt` and
`<leg>-<subtest>.wineserver-sample.txt`, both named on that line; without a raw
directory they go to the runner's stderr. They are the one account of where a
hang was: the raw log of a process parked in a syscall ends in that line and
nothing else, and a thread parked in `wine_server_call` shows nothing of the
server that owes it a reply. The server is matched on two things, so no other
prefix's is ever read: the binary it was exec'd from, which the Makefile names
with `--wineserver` out of the same Wine as the loader, and the directory
it works from, which wineserver names after the device and inode of the prefix
it serves. When no such server is running, the file says so instead of failing
the leg. Both samples are written before the kill. A killed process, for its
budget or for a GPU-hang line, that has not ended 10 s after the SIGKILL is
stuck in its exit, in a kernel wait the signal does not interrupt: the runner
stops waiting for it, prints a line naming the process and what it was killed
for, lists the Wine processes still running (`ps` state, where `E` is a
process in its exit) with a `sample` of each, and keeps the same account at
the end of the raw log. A process killed at its budget then ends the leg
with exit code 2; one killed on a GPU-hang line keeps the hang's verdict,
exit code 3, so the job is rerun as any GPU hang is. Every other wait of
the runner is bounded too: each helper tool (`sample`, `ps`, `lsof`,
`wine --version`, the session restart's steps) is killed at its deadline
and reaped within the same 10 s.
A run without the framework's `tests executed` summary is a crash
whatever else it holds, and this line is what tells an unhandled Win32
exception (Wine ends the process with the exception code, of which unix keeps
the low byte: `code 5` is an access violation) from a signal (11 `SIGSEGV`,
10 `SIGBUS`, 6 `SIGABRT`, 9 `SIGKILL`).
A run that reached its summary reads `code 0` once a device existed (the layer
ends the process from its detach, see CONTRIBUTING.md), else the framework's
failure count capped at 255.
Each process is also told `log.dir=Z:<dir>/<leg>-<subtest>`, so its log file
(`d3d9_test-<pid>.log`, and any GPU trace) lands in a directory beside its raw
output, one per process. The runner's `--log <filter>` (`LOG=` for the Makefile
targets) is the `RUST_LOG` those processes run under; the default `off` writes
nothing, and the crash handlers' lines then go to stderr, i.e. into the raw log.

A repeat run (`make conformance-isolate REPEAT=<n>`) keeps every run,
`<leg>-<subtest>-<n>.log`, with its own log directory. Dispatching the workflow
with `conformance_repeat=<n>` runs it on every conformance job, under
`LOG=debug`, and uploads the lot as `conformance-raw-<leg>`: the way to
make a subtest that dies one run in a few die in one sitting, on the machine
where it does.

In CI the raw artifact of every conformance job also carries `system/`: the
system log of the job's span (the job budget plus five minutes), with the
kernel and GPU lines the e2e legs collect and every line of the `wine`
processes that is an error or fault or names an exception, and
`collection-status.txt` saying what was collected and how. A sample shows
where a hung process waits; when it waits on a main-thread request after
AppKit swallowed an Objective-C exception (the sample then has a thread
named `SOME_OTHER_THREAD_SWALLOWED_AT_LEAST_ONE_EXCEPTION`), the system log
is where AppKit reports the exception, if it logs it there and does not
redact it.

### The test binaries

The test binaries are the `{i386,x86_64}-windows/d3d9_test.exe` of the
pinned Mach9 release (athei/mach9), under its `lib/wine/tests`, and every
leg runs that one build: a site is named by its `file:line`, which moves
between Wine versions (v0.9.2 ships Wine 12.0-rc3's tests), so one
classification list can only serve one build of the tests. `WINE_TESTS`
names the directory. Unless it is given, the conformance targets run the
tests of the release the Makefile pins (`WINE_RELEASE`), which `make
wine-tests` fetches once into a cache the worktrees share, so the Wine
`WINE_SDK` names decides only what runs them; `docs/BUILDING.md` says where
the cache lives. The binaries are not vendored here: they are large and
drift with the Wine version, so `baseline.txt` records the Wine version it
was taken against instead.

The runner is the Rust tool `mtld3d-conformance` (`unix/conformance/`). It takes
the loader and one test binary as explicit paths (`--wine`, `--exe`, plus
`--arch` as the label to record under) and resolves nothing itself: every Wine
location lives in the Makefile. One invocation therefore covers one leg,
which is what lets the 32-bit and 64-bit gates, and the native and scaled
variants, be separate CI jobs, and `--update-baseline` rewrites only its own
leg's entries. It runs each
subtest as its own process, so a crash in one cannot poison another's counts,
with Metal API validation left on in `nslog` mode (it logs rather than aborting,
so it cannot mask the failure counts) and with our logs and Wine's debug
channels silenced.

A subtest that reports a refused display-mode restore (`Failed to restore
display modes`, which only `device.c/test_mode_change` prints) leaves the mode
it wrote with `CDS_UPDATEREGISTRY` as the session's desktop, and every later
process of the prefix would start from it. win32u keeps that state in
volatile registry keys that a wineserver builds from the display when it
starts, so the runner then starts the prefix's session again, in the steps the
Makefile's prefix configuration ends with (`wineserver -k`, `wineserver -w`,
`wineserver -p`, `wine wineboot`, then `wineserver -k0` to check that a
server stayed), with the prefix and `WINEMSYNC` named for each, and the next
subtest, the next run of a repeat or the next leg starts from the display's
own mode. A mode-set could not do that: the display's own mode need not be
one win32u lists (see `device.c/test_mode_change`). The restart holds the
prefix's configure lock (`<prefix>/.mtld3d-configure.lock`, the flock
`configure-test-prefix` holds while it ends and boots a server), asking for it
again while another run holds it until its 120 s budget runs out, so a leg
configuring the same prefix meanwhile waits instead of booting a second
server; a lock it never gets, or one the system refuses for another reason
(named at once), leaves the session as it is. The runner's stderr and the
raw log, ahead of its last line, say that it happened and how long it took,
or why it did not or which step failed; a failed step fails nothing, since
the next subtest's process starts a session of its own, and a step still
running at the deadline is killed (the step itself, not what it started). A
run that ends on a GPU hang restarts nothing, since the leg ends with it.

Ending the server ends every process of the session, every other run in that
prefix included, so this happens only where the restore was refused, which is
on a display below 60 Hz under a Wine without the fix of issue #1183, such as
upstream Wine or another bundle (the condition is under
`device.c/test_mode_change`); a Mac driving an external display at 59.94 Hz
or 50 Hz is one. Mach9's Wine, the release `WINE_RELEASE` pins, lists every
size at the display's own rate below 60 Hz too, so under it the restore
works at any refresh rate. Under any Wine it works on a display at 60 Hz or
above. Where the restore works, no run restarts anything. The tests of the
same subtest that run after a refused restore still run on the mode it left;
the runner cannot reach into a running subtest. The baseline is recorded
with Mach9's Wine on displays at 60 Hz or above and lists none of the
restore sites. Under a Wine without the fix, a local run on a 50 Hz or
59.94 Hz display fails device.c 5594, 5614, 5637, 5672 and 5896
(`test_mode_change`), 14930 and 14955 (`test_cursor_clipping`) and 15081
(`test_window_position`), because the restore is refused.

The layer's validation *errors* are reported, deduplicated, as
`metal-validation:` lines; its *warnings* are ignored. A warning is a
performance hint, not misuse (a resource bound to an encoder no draw went on to
read, a state setter overwritten before the next draw), and a leg emits
thousands of them, so leaving them on buried the error lines in output that
looked identical. A `metal-validation:` line therefore means the layer
committed API misuse, so any of them fails the leg. The expected number is
zero, kept as a constant in the runner next to the reporting code rather than
in `baseline.txt`, which records machine-owned per-site counts and nothing
else. There is no tolerance to keep in step: a leg that logs a message has
started misusing Metal, and the fix is the misuse, not the number.

The layer writes a report as a headline naming the check that fired
(`Sampler Descriptor Validation`) followed by unadorned detail lines, and the
detail is the half that names what was rejected. The runner keeps them
together: a recognised line opens a message and the lines under it are its
detail, up to the next `NSLog` line, Wine channel line or blank line, so the
whole report reaches the log indented under its `metal-validation:` line
instead of only in the raw output. One report counts once.

This is **not** part of `make test`: many checks fail by design (see below), so
it is a tracked-score tool, not a pass/fail gate on zero. The runner exits
non-zero on a *regression* vs the baseline — a per-site failure count that went
up, a new failing site, or a subtest that started crashing — and equally on a
*stale baseline* — a count that dropped, a site that disappeared, or a crash
that cleared. An improvement fails the gate on purpose: tolerating it would let
baseline.txt overstate reality, and the surplus becomes a budget a later
regression can hide in. The fix for a stale baseline is `make
conformance-baseline` plus the matching triage edit here, not a code hunt. The
`flaky` and `ceiling` classes are the two tolerances (see below).

A recognized upstream skip is an absent measurement, not a passing assertion.
The runner retains the skip line separately from failures and reports the
bypassed assertion as `SKIPPED`, without requiring a re-record. This applies
only to the reviewed source location and message below, in a completed
subtest with no failure at the affected assertion. Other missing failures
still gate as stale, and crashes and counts above the pin still gate.
Baseline recording retains an explicitly skipped assertion's prior count and
reports that retention; it never invents a count when no prior pin exists.

Metal validation is the third verdict, and it is independent of the counts: a
leg that logged any `metal-validation:` line exits non-zero even when every
site holds its pin, because API misuse is invisible to a pass/fail count. A
`--update-baseline` or `--repeat` run never gates, so neither one applies it.

## Kept divergences

Divergences from D3D9 kept on purpose, because closing them costs frame time,
memory, or a game that relies on the looser behaviour. `docs/STATUS.md` lists them
in one line each; this section is where the reasoning lives. Where Wine's
suite observes a divergence, the cluster below carries the site-level detail
and is named here; the rest have no conformance site and this is their only
record. A knob, where one makes sense, is named with its default.

- **The final colour of a `ps_1_x` shader has no limit in MSL.** D3D9's text
  says nothing about the range of `r0` at the end. Both rasterizers by
  Microsoft, WARP and the reference one, limit all four lanes to 0 to 1 ahead
  of the alpha test, the fog and the blend; for a NaN, WARP draws 0 and the
  reference one the NaN. The AIR shaders do the same and draw 0. The MSL
  shaders keep their output, so the two differ on purpose. Wine, Mesa's nine
  and DXVK's shader converter (dxbc-spirv, `emitColorStore` in
  `sm3_io_map.cpp`) write `r0` without a limit. `shader.language` picks the
  form.
- **A texture stage that selects, multiplies or blends has no limit in MSL.**
  WARP and the reference rasterizer limit the result of every fixed-function
  stage to 0 to 1, colour and alpha, and leave the texel itself as it is: a
  texel of 3 selected by one stage and less 1 in the next gives 0, and -2 times
  -2 gives 1. The AIR shaders do the same. The MSL shaders limit the operations
  that add, subtract or scale and pass a texel outside the range through the
  others.
- **`_centroid` has no effect in MSL, and neither have colours their own.**
  D3D9's text gives every colour input from `ps_2_0` on the `_centroid`
  modifier, which keeps a value within the range of the triangle where a pixel
  is covered in part and its centre is not. The AIR shaders follow the text, in
  a variant only a multisampled target draws with (`VariantFlags::MULTISAMPLED`),
  since it takes GPU time. With 4 samples WARP and the reference rasterizer
  agree on `ps_3_0`; in `ps_2_x` only the reference one does it for `v#`. In
  `ps_1_x` both read the colours at the centre and limit nothing, and so do the
  AIR shaders. The argument colours of the texture stages leave the range on
  WARP and not on the reference one, and AIR limits the result of the stage. The
  MSL shaders interpolate everything to the centre. With one sample there is no
  difference.
- **`D3DTOP_BUMPENVMAPLUMINANCE` scales the alpha in MSL.** WARP and the
  reference rasterizer multiply only red, green and blue of the next stage's
  texel by the luminance, which is limited to 0 to 1, and so do the AIR
  shaders. `texbeml` of `ps_1_x` is another rule: the AIR shaders scale all
  four lanes without a limit, as D3D9 documents, and the MSL shaders limit the
  luminance and leave the alpha.
- **`logp` of `vs_1_1` has one result in MSL.** WARP and the reference
  rasterizer give the exponent in x, the mantissa from 1 to 2 in y, the
  logarithm in z and 1 in w, and so do the AIR shaders. The MSL shaders give
  the logarithm in every lane, which is what `vs_2_0` and later do on all of
  them.
- **The power of the whole part in `expp` of `vs_1_1` is not exact in MSL.**
  The AIR shaders put `2^floor(x)` together from its bits. The MSL shaders take
  it from `exp2`, which can be a last bit off, and `mov a0` then rounds it to
  the row below. Below the normal numbers the power is zero in both.
- **A light can miss a vertex at the end of its range in MSL.** D3D9 leaves out
  a point or spot light beyond its range, so one exactly that far away counts.
  The AIR shaders compare the squares of the two. The MSL shaders compare the
  range with the root the GPU computes, which can be a last bit too long: on an
  Apple M5 a light with a range of 3.5 leaves a vertex 3.5 away dark.
- **MSL transforms a normal by a tiny or singular matrix.** WARP and the
  reference rasterizer leave the normal of the vertex as it is where the world
  matrix times the view has a determinant of zero, and take the inverse of
  every other matrix, however small or flat, and so do the AIR shaders. The MSL
  shaders multiply the normal with the matrix up to a determinant of 1e-12. The
  singular matrix of `lighting_test` gives one colour either way.
- **MSL limits `N.L` of each light to one.** WARP and the reference rasterizer
  limit it below by zero alone, before the colour of the light, and limit the
  sum of the lights at the end, and so do the AIR shaders. It shows with a
  normal longer than one, which a world matrix that shrinks gives without
  `D3DRS_NORMALIZENORMALS`.
- **MSL lights the alpha of the specular colour.** WARP and the reference
  rasterizer give the alpha of the specular material source, limited to 0 to
  1, whatever light there is, and so do the AIR shaders. The MSL shaders
  multiply it with the highlight and the alpha of the light's specular colour.
- **A sphere map has three components in MSL.** WARP and the reference
  rasterizer transform the coordinate of `D3DTSS_TCI_SPHEREMAP` as a set of two
  components, `(x, y, 1, 0)`, and a projected one without a matrix is divided
  by `y`; the AIR shaders do the same. The MSL shaders transform
  `(x, y, 0, 1)`. Without a texture transform there is no difference, which is
  what `test_generated_texcoords` draws. For a reflection of `(0, 0, 1)` the
  equation divides zero by zero, as the MSL shaders do. The reference
  rasterizer gives the centre, `(0.5, 0.5)`, and so do the AIR shaders; WARP
  does for a vertex without a normal and no local viewer, and else has no
  number.
- **MSL reflects the direction from the eye without a local viewer.** With
  `D3DRS_LOCALVIEWER = FALSE` WARP and the reference rasterizer give
  `D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR` and `D3DTSS_TCI_SPHEREMAP` the
  reflection of `(0, 0, 1)`, and so do the AIR shaders. The MSL shaders reflect
  the direction to the vertex, as with a local viewer, which is the default and
  what `test_generated_texcoords` draws.
- **A blended normal goes through the matrices, not their inverses.** WARP and
  the reference rasterizer transform the normal of a blended vertex by the
  inverse transpose of each world matrix times the view, by the weights, and
  leave it as it is for a matrix without an inverse. Both shader languages
  multiply it with the 3x3 block of each matrix, which is the same for a
  rotation. In the shader the inverses of 4x4 matrices add 8 % to the GPU time
  of a lit vertex stage with two matrices, 12 % with three and 16 % with four.
- **`IDirect3DTexture9::LockRect` serves a level of a DEFAULT-pool 2D texture
  created without `D3DUSAGE_DYNAMIC`**, which D3D9 rejects. The surface entry
  point, cube and volume locks still reject it. A game that streams into such
  a texture would otherwise lose every upload. The cost is system memory: the
  level's staging, released once its upload retires, is re-created, and a
  lock after that release without `D3DLOCK_DISCARD` reads the level back from
  the GPU, one blocking flush and blit per lock (warned once per texture), or
  starts from zero when the GPU never received the level. A `D3DLOCK_DISCARD`
  lock of a released level takes the re-created pages as allocated, a released
  resource's bytes; a lock D3D9 rejects has no contents to keep, and zeroing
  would cost a memset at every such lock after a release. A render-target
  texture, and a shared texture an extended device opened whatever its
  usage, holds no staging until a CPU path first needs a level, and every
  lock of a level reads it back from the GPU first, unless the level holds a
  CPU write no upload has carried yet. No knob.
- **The last reported mip levels of a scaled render-target texture can share
  one rasterized level.** A render-target or depth texture at the reported
  back-buffer size reports the chain of that size, but rasterizes at
  `render.scale` of it, and a smaller base can hold a shorter chain: 640x480
  has ten levels, its 480x360 at 0.75 nine. The Metal texture holds the
  shorter chain (`rasterized_level_count` in `windows/core/src/render_scale.rs`)
  and every reported level past it lands on its last level (`rasterized_level`),
  so a draw, fill, copy or write into one of those tail levels is seen by the
  others. The shared Metal level is 1x1, so a read of any shared level returns
  that one texel's colour across the whole level. At a scale of 0.67 or more
  two levels share, each at most 2 texels on a side; from 0.5, two share and
  one of them can be 3 texels on a side; below 0.5 more levels share (three
  at 0.25 to 0.49, each at most 7 texels on a side, and more below that,
  down to the 0.01 `render.scale` accepts). What such a texture holds at the
  scale is already a resample of what D3D9 would. Giving every reported level
  its own Metal level would need a chain longer than its base allows;
  declining the scale for such a texture would pair it with a scaled
  depth-stencil of a different size. A texture created with a shared tail
  logs it once at info. No knob.
- **A back buffer larger than the panel of a scaled screen rasterizes at the
  panel's pixels.** In a scaled display mode ("More Space") the screen's
  backing store is larger than its panel and the display scales every
  composited frame down to the panel, so a back buffer above the panel on
  either axis (a maximized window, or fullscreen at the desktop size) shows
  no more pixels than the panel has. It rasterizes at back buffer x panel /
  backing per axis, rounded once with the user's `render.scale` when both
  apply (`panel_fit` and `RenderScale::compose` in
  `windows/core/src/render_scale.rs`); present then copies it 1:1 into the
  drawable capped at the panel (`panel_drawable_size` in
  `unix/shared/src/render_size.rs`, the same rounding). D3D9 renders at the
  back-buffer size, so what the game reads back (`GetRenderTargetData`,
  `GetFrontBufferData`, a lockable back buffer) is resampled from the
  smaller image, the way it is under `render.scale`; what the game observes
  of the size (`GetDesc`, viewports, the client rect, the mouse) stays
  logical. Rendering the full size costs about 40% more pixels for nothing
  the display shows. A local display at its default mode is not scaled, so
  a local run never engages the fit. The CI runner's screen is scaled down
  to its panel (1920x1080 under a 2048x1536 desktop), so there the fit
  engages for a back buffer wider than 1920 or taller than 1080, and CI's
  legs are the runs that see it. Knob: `render.panelFit`, default `true`.
- **`GetData(D3DGETDATA_FLUSH)` can answer a pending occlusion query at once**
  instead of waiting for the GPU. Off by default. This saves API-thread time
  only for a title verified to use the poll as a submission throttle, without
  reading the count or gating reuse of CPU-writable dynamic storage. Metal
  does not track a CPU write through `D3DLOCK_NOOVERWRITE` into pages a queued
  draw still reads, so an immediate answer cannot safely fence that reuse. The
  `wow` profile currently turns it on because skipping its loading-screen waits
  was measured to save seconds per load; that benefit does not establish the
  absence of this hazard. Knob: `query.flushImmediate`, default `false`.
- EVENT query polls queue their open frame even without `D3DGETDATA_FLUSH`.
  D3D9 permits a poll without the flag to remain pending indefinitely. We
  make progress for callers that fence storage reuse before Present without
  setting the flag. When the END fences the frame being recorded, the first
  poll splits that frame and queues its work on the existing bounded encoder
  channel; later polls only read retirement. An END issued before anything
  is recorded since the last frame swap fences the frame that swap handed
  over, since every command before the END is in that frame or an earlier
  one, so its polls queue nothing.
  There is no synchronous encoder or submit completion wait, but admission
  can backpressure like Present. Completion still requires GPU retirement,
  unless the next entry's knob is on. No knob.
- **An EVENT query poll can answer completed at once** instead of waiting for
  the GPU to retire the frame the query's END fences. Off by default. A title
  that polls the query only to keep the CPU from running ahead of the GPU
  gains nothing from the real answer, because the encoder and submit threads
  already bound how far ahead it can get; waiting for retirement makes its
  CPU and GPU work run back to back instead. The immediate answer cannot fence
  reuse of CPU-writable dynamic storage behind a `D3DLOCK_NOOVERWRITE` lock,
  so it is only for titles verified not to rely on that. The `wow` profile
  turns it on for `gxFixLag`, which took 3.3.5a from 120 FPS to 77 with the
  same GPU time per frame; through 0.9.0 every EVENT poll answered at once
  on both clients. Knob: `query.eventImmediate`, default `false`.
- **Depth is discarded at every `Present` on a surface nothing samples.**
  D3D9 keeps a depth-stencil surface's contents across `Present`
  and leaves them undefined only when the game asks for it:
  `D3DPRESENTFLAG_DISCARD_DEPTHSTENCIL` on the presenting swap chain, for
  whichever surface is bound at that `Present`, or `Discard = TRUE` passed
  to `CreateDepthStencilSurface`. For depth we
  consult neither. The last pass of a frame to use a depth surface stores
  no depth (store-action Rule B) and the first pass of the next frame loads
  none (Rule A), unless the surface is sampleable or has been bound as a
  texture. Preserving depth costs a store and a load of every depth surface
  on every frame of every game that clears it anyway, which is all tested
  ones. Content that tests against depth from an earlier frame without
  clearing reads undefined values.
  Stencil follows D3D9. A stencil plane written since its surface was
  created is kept, and a stencil clear counts as a write, since content
  draws a stencil mask once and tests against it in later frames. Keeping
  it costs a stencil store at the end of each frame, plus a stencil load
  and store on every pass after the last depth use that still has the depth
  surface bound. The next frame's first stencil load stays too, unless that
  frame opens with a stencil clear. A surface the game asked to discard (by
  either of the two above) drops its stencil at `Present` and loads it as
  undefined in the next frame. D3D9 also drops a surface the game switches
  away from while the flag is set; that drop is not modelled, so such a
  surface keeps its stencil. Sites: `z_range_test` and `texdepth_test`
  below, and `d3d8/visual.c/z_range_test`. No knob: the gates are
  compile-time constants in `windows/core/src/passes.rs`.
- **A multisampled `D3DSWAPEFFECT_DISCARD` back buffer starts a frame on
  opaque black when nothing clears it.** D3D9 leaves the contents undefined
  after `Present`, so no conformance site covers it. A submission that draws
  into the back buffer and presents it resolves it and drops the samples,
  since storing them writes the whole multisampled texture every frame (59 MB
  at 2560x1440 and 4x). Samples an earlier submission of the frame stored
  stay when the presenting one draws nothing, and then load. Without
  multisampling the first pass loads an earlier frame, which is what DXVK
  shows in both cases. Black is the colour a new back buffer holds. No knob.
- **A partial `Lock` of a dynamic vertex buffer without
  `D3DLOCK_DISCARD` returns a pointer into memory a queued draw may still
  read.** D3D9 keeps the game's writes from landing under a draw the GPU has
  not reached; here `D3DLOCK_NOOVERWRITE` semantics apply by default. Matching
  D3D9 means stalling or renaming the backing on every such lock, and a
  dynamic buffer is what a UI or particle batcher locks dozens of times per
  frame. The rename path has been measured peaking near 1.4 GB of retained
  backings, which is why `memory.vbibRetentionCapMB` exists. Index buffers
  are not part of this divergence and keep D3D9's behaviour for this lock
  (`settle_index_lock` in `windows/core/src/buffer_rename.rs`): each one
  records the bytes its indexed draws read per submission, drops those of
  submissions the GPU has retired, and a plain partial lock over what
  remains gets a fresh backing with every byte copied, or waits for those
  draws while another lock is open, while a lock beside them stays in
  place. A NOOVERWRITE lock gets the same test against the reads recorded
  at the last lock without that flag, since its promise covers only the
  draws after that lock. A vertex buffer cannot make that test: an indexed
  draw's vertex range is known only from below
  (`indexed_vb_range_lower_bound` in `windows/core/src/dirty_range.rs`), so
  every lock above a draw's base vertex would overlap and a batcher would
  rename on every lock. For both buffer kinds, a DISCARD or plain
  whole-buffer lock taken while another lock is open, and while a queued
  draw still reads the buffer, gets a fresh backing, so the earlier lock's
  pointer no longer addresses the live one; the old backing stays allocated
  until the last `Unlock` (`windows/core/src/open_locks.rs`), so the
  pointer stays valid but what is written through it reaches no later
  draw. Site:
  `test_map_synchronisation` below. No knob.
- **A contended `D3DLOCK_DISCARD` lock of a DEFAULT-pool texture level, cube
  face or offscreen plain surface hands out a released resource's bytes.**
  DISCARD is honoured on every whole-level DEFAULT-pool `LockRect` whatever
  the usage (`honoured_lock_flags` in `windows/core/src/texture_staging.rs`),
  and an offscreen plain surface locks through its backing texture's level;
  a volume's `LockBox` ignores the flag, and its rename copies the old
  contents. When an upload still reads the level's pages, the lock renames
  to a fresh page-box box (`rename_staging` and `rename_cube_staging` in
  `windows/d3d9/src/texture.rs`) that nothing zeroes, and its `UnlockRect`
  publishes the whole level, so texels the caller leaves unwritten sample
  what the box's last owner left there. D3D9 leaves the contents after
  `D3DLOCK_DISCARD` undefined. Zeroing the box would cost a level-sized
  memset on every contended DISCARD lock, the per-frame path of a streamed
  dynamic texture. What stays defined: the first lock of a subresource,
  `D3DLOCK_DISCARD` included, hands out zero. No knob.
- **A DEFAULT-pool `D3DUSAGE_WRITEONLY` static vertex or index buffer keeps
  no CPU copy once every byte has reached the GPU.** D3D9 preserves contents
  across a plain `Lock` whatever the usage says, so a title that reads back
  through the pointer sees zeros, and one that writes past its announced
  window loses those bytes (warned once). Inside a large-address-aware 32-bit
  title those copies measured near a gigabyte of the 4 GiB the title needs
  itself. An indexed triangle fan on a released index buffer copies it back
  off the GPU once, at one mid-frame GPU wait. Knobs: `buffer.ignoreLockBounds`
  keeps the copy, default `false`; `buffer.drawTimeUpload` keeps it and moves
  the upload from `Unlock` to the next draw, so a title that writes through
  the pointer after `Unlock` (undefined in D3D9) gets those writes drawn,
  default `false`.
- **A vertex or index buffer other than a DEFAULT-pool `D3DUSAGE_DYNAMIC`
  one uploads only the range its `Lock` names.** Its CPU staging is apart
  from the device buffer, and a write through the lock pointer outside that
  range never reaches the GPU. Native uploads the whole buffer on unlock
  except from `D3DPOOL_MANAGED`. A whole-buffer range always overlaps a
  range a draw already read, so it renames the buffer with a full preserve
  copy, which costs an order of magnitude of frame time in titles that
  re-lock a large static buffer several times a frame (the `mtld3d.conf`
  entry names them). `visual.c/test_map_partial_range` observes it. Knob:
  `buffer.ignoreLockBounds`, default `false`, uploads the whole buffer from
  every staged pool, `MANAGED` included.
- **The window procedure mtld3d subclasses is the device window's, and it
  follows a `Reset` that names another one.** D3D9 subclasses the focus
  window and leaves that subclass where it is across a retarget. Our hook is
  what realizes the D3D9 cursor over the client area and what keeps a windowed
  back buffer matching the client rect, so it belongs on the window the device
  presents into rather than on the one that holds focus. Sites: `test_wndproc`
  and `test_wndproc_windowed` for where the hook sits,
  `test_device_window_reset` for its following a retarget, all below. No knob.
- **A fullscreen device that only `D3DPOOL_MANAGED` textures still hold leaves
  fullscreen.** Every texture holds a reference on its device, so a device
  whose application kept a managed texture lives on past the application's
  last `Release`, and D3D9 keeps it fullscreen for as long. An application
  that recreates its device on the same window would then have the new
  device save the fullscreen window as the one to put back, and lose its own
  display mode when the texture moves to the new device and ends the old
  one. The device gives the window and the display mode back at the `Release`
  that leaves it to the textures, and works on otherwise. No conformance
  site. No knob.
- **A hidden Win32 cursor, not the bitmap's size, has a fullscreen cursor drawn
  apart from the pointer.** wined3d makes a 32x32 bitmap the thread's HCURSOR,
  which a `ShowCursor` count below zero hides with it, and moves the pointer in
  `SetCursorPosition`. Any other size it draws into the back buffer at the last
  position passed, whatever the count, and leaves the pointer alone. The device
  makes every size the thread's HCURSOR. While the count is below zero and the
  D3D cursor is shown, a fullscreen `SetCursorPosition` has the overlay draw it
  there instead, at every size, and leaves the pointer alone. That leaves a
  32x32 cursor positioned under a hide shown where wined3d shows none, one of
  another size hidden until the game positions it, and one of another size
  moving the pointer while the Win32 cursor shows. The suite calls
  `SetCursorPosition` only on a windowed device (`test_cursor_pos`), so no site
  observes any of them. No knob.
- **A rejected `Reset` leaves render target 0 on the back buffer and the
  depth stencil on the implicit surface.** Like a successful one it releases
  every binding and returns every state to its default before it fails, and
  it leaves the attachments a successful `Reset` leaves. Wine and DXVK unbind
  both before their outstanding-resource check and do not bind them again on
  failure, so `GetRenderTarget(0)` and `GetDepthStencilSurface` answer
  `D3DERR_NOTFOUND` there. What Windows answers is not observable: no d3d9
  test reads the device after a rejected `Reset`, and Wine's d3d8
  `test_reset` keeps its `GetIndices` after one under `if (0)` because it
  crashes on Windows. The layer has no state without render target 0: the
  pass machine, the snapshot and every draw path assume one, so an unbound
  slot 0 would be a new device state for a device that can do nothing but
  `Reset` again. No site observes it. No knob.
- **A texture whose Metal allocation is refused at an extent within the
  reported limits still creates.** `CreateTexture`, `CreateCubeTexture` and
  `CreateVolumeTexture` record the Metal texture's creation into the frame
  and return; the encoder thread makes it before any operation that uses it.
  When Metal returns nil there, the refusal is logged with the descriptor and
  the device's memory figures, the texture samples as opaque black, and the
  uploads into it and draws and copies through it are dropped, each logged.
  Wine and DXVK allocate at the create and answer `E_OUTOFMEMORY` or
  `D3DERR_OUTOFVIDEOMEMORY` when it fails. Answering at the create here would
  make every texture create wait on the encoder thread, which owns the
  texture records, or move the allocation onto the API thread, on the
  streaming path that loads thousands of textures, for a failure Metal
  reports only when the GPU is out of memory. A width or height past
  `MaxTextureWidth` or `MaxTextureHeight` is refused at the create with
  `D3DERR_NOTAVAILABLE`, as Wine refuses a texture past its 2D limit. A
  volume past `MaxVolumeExtent` on any axis is refused the same way, which is
  ours alone: Wine checks no 3D limit and DXVK checks no size, but Metal
  aborts the process on a 3D descriptor past it. No site observes the
  deferred refusal. No knob.
- **`ATI1` creates where no query offers it.** `CreateTexture` makes a 2D
  `ATI1` texture in every pool and `CreateOffscreenPlainSurface` a plain
  surface in every pool it takes, backed by BC4, while `CheckDeviceFormat`
  answers `D3DERR_NOTAVAILABLE` for the format on every resource type. The
  lock of such a level reports the BC4 block pitch, eight bytes per
  four-texel block row, where D3D9 drivers report the format as if it held a
  byte per texel and the application works the block layout out itself.
  Advertising the format would move titles that probe for it, Half-Life 2
  and Team Fortress 2 among them, onto a path no tested title runs; refusing
  the create would end a title that makes one without probing. Reporting the
  D3D9 pitch would need staging sized to that pitch and lock offsets in it
  rather than in the block layout the upload reads, on every lock path.
  Wine's `test_surface_blocks` accepts a create of an extension format the
  queries refuse (`may_succeed`), so no site observes the split. No knob:
  either side of it is a behaviour change for a title, not a trade.
- **`D16_LOCKABLE` and `D32F_LOCKABLE` create where no query offers them.**
  The auto depth-stencil of `CreateDevice` and `Reset`, and a
  `CreateTexture` with `D3DUSAGE_DEPTHSTENCIL`, take either format and serve
  its depth on `Depth32Float`, while `CheckDeviceFormat`,
  `CheckDepthStencilMatch` and a standalone `CreateDepthStencilSurface`
  refuse both. What the formats promise beyond depth is a `LockRect` of the
  depth surface, and the layer keeps no CPU copy of depth to hand back, so
  that lock answers `D3DERR_INVALIDCALL`, warned once. They are
  single-sampled; a multisampled swap chain refuses them, as
  `CheckDeviceMultiSampleType` does, which DXVK refuses too. Wine serves
  both formats and DXVK serves each on some vendors, so a title can ask for
  one as its auto depth-stencil without probing; refusing the create would
  end that title where it otherwise runs with a working depth test and only
  the lock missing. Advertising them would promise the lock. Wine's tests
  probe both formats before using them (`test_clear_different_size_surfaces`
  falls back to D24S8, and the fetch4 and shadow tests skip them), so no
  site observes the split. No knob: the lock a knob would restore does not
  exist.
- **`CreateDevice` and `Reset` substitute a BGRA8 back buffer for any
  format.** The layer presents one drawable format, so a back buffer asked
  for in R5G6B5, A1R5G5B5, X1R5G5B5, A2R10G10B10, a float or any other
  format is created BGRA8, warned once, and reports X8R8G8B8 from
  `GetDesc`; A8R8G8B8 and X8R8G8B8 keep their own. D3D9 refuses a format
  outside its back-buffer set (DXVK answers `D3DERR_INVALIDCALL`), and a
  16-bit back buffer would need a conversion pass on every present.
  `CheckDeviceType` answers only formats inside that set, the 16-bit ones
  where the device renders into them as `test_display_formats` requires, so
  a title that probes lands on a standard format; one that skips the probe
  keeps a device rather than losing it. No knob.
- **`CheckDeviceFormatConversion` refuses A2R10G10B10 to X8R8G8B8 and
  R5G6B5.** DXVK and wined3d answer `D3D_OK` for both pairs, and StretchRect
  converts them here too. D3D9 states no rule against them: it lists
  A2R10G10B10 as a back buffer without restriction. Native drivers do not
  offer it as a windowed back buffer (DXVK's `d3d9_monitor.cpp` records
  that), and `test_display_formats` expects windowed `CheckDeviceType` to
  accept every back buffer that renders and converts to the display format.
  The test passes on those drivers, so one that renders the format has to
  refuse the conversion. DXVK refuses the windowed back buffer and accepts
  the conversion, which breaks the rule the test checks. A title that asks
  before it copies takes its fallback; one that does not ask gets the copy.
  No knob.
- **`D3DRS_MULTISAMPLEANTIALIAS = FALSE` is ignored.** Metal ties the sample
  count to the pass's attachments with no per-draw override.
  `D3DPRASTERCAPS_MULTISAMPLE_TOGGLE` is not advertised, which is how D3D9
  says the toggle is unavailable, and the first write is logged. No knob.
- **A `D3DSAMP_BORDERCOLOR` other than the three Metal presets reads as
  opaque black.** Under `D3DTADDRESS_BORDER` D3D9 returns the colour the game
  set, and the reference implementations pass it to their samplers. A Metal
  sampler takes only transparent black, opaque black or opaque white
  (`MTLSamplerBorderColor`), so those three map exactly and every other
  colour takes opaque black, logged once per colour. Returning an arbitrary
  colour would take a coordinate test and a select around every sample of a
  stage that addresses by border, carried in each shader as a variant bit and
  a per-stage colour uniform, while the common use, a shadow map whose
  outside reads as lit or as shadowed, needs white or black. Wine's suite
  sets a non-preset border colour only on a cube texture, where the border is
  never read, so no site observes it. No knob: the behaviour a knob would
  restore needs a shader path the layer does not have, so there is nothing
  to trade.
- **`display.maxResolutions` bounds the sizes a game enumerates.** Unset, as
  in the suite, the adapter lists every settable size at every refresh rate
  Wine lists, as a driver does. Set, `EnumAdapterModes` and the main module's
  `EnumDisplaySettings` offer at most that many sizes, the largest by pixel
  count and always the desktop's, each still at every rate, while a
  fullscreen request for any settable size is still set. It exists for menus
  built with a fixed number of entries: World of Warcraft 1.12 lists each
  size of at least 800x600 its `EnumDisplaySettingsA` walk finds once, in a
  dropdown of 32 buttons, and Wine's emulated list of forty-odd sizes made
  opening Video Options fail with a Lua error. The `wow` profile sets 32. No
  site observes it.
- **A windowed device's `SetGammaRamp` changes nothing on screen**, and only
  the implicit swap chain carries a ramp at all. The ramp is stored and
  `GetGammaRamp` reports it back either way, and it starts applying as soon as
  a `Reset` takes the device fullscreen. D3D9 ramps the whole desktop for a
  windowed device, through a path that outlives the process that asked for it;
  that is the display's configuration rather than this window's frame, and the
  present pass is the only place we are willing to carry a ramp. A second
  device, or the compositor, would otherwise inherit a brightness a game set
  for itself. The hardware cursor keeps its own brightness for the same
  reason: macOS composites it and no API ramps it. Wine's suite has no
  `GammaRamp` coverage, so no site observes any of this. No knob: the
  behaviour a knob would restore is one we cannot implement, not a trade.
- **A draw whose shader library or render pipeline is still building can be
  left out of its frame.** D3D9 draws every call in the frame that makes it.
  A first-use Metal compile takes tens of milliseconds, and building it
  inline stalls that frame by as much; building it on a worker thread and
  leaving the draw out until it lands trades one or two frames of a missing
  draw for no stall. A draw is left out only when every colour target its
  pass attaches, the back buffer included, was cleared whole in this frame
  and the one before, and the depth and stencil planes it tests or writes
  were cleared in both frames too: those are rebuilt every frame, so the
  draw appears once its build lands. One clear does not qualify,
  because a target cleared and drawn once, at load, is cleared exactly when
  its shaders are cold. A draw into any other target, and every draw while
  an occlusion query counts, is kept in its frame, whose submission waits
  for its build, and so is a draw into a target that was copied or sampled
  into kept content in the last 600 frames. Only the first frame of such a
  read can miss a skipped draw (one more per `StretchRect` or mid-frame
  flush on the way to the kept target), and a read-back to system memory,
  such as a screenshot, sees the frame as drawn, skipped draws included. The
  discard-effect back buffer does not count as kept content here: a picture
  first drawn into a target cleared every frame and then put on an uncleared
  back buffer once can stay missing until it is drawn again. So can a
  picture drawn in the last of several cleared frames, when the frames after
  it no longer clear the target: two clears in a row are evidence of a
  rebuilt target, not proof. The runner pins the knob off, so no site
  observes it. Knob:
  `shader.asyncCompile`, default `true`.
- **`GetRenderTargetData` from an X render target into its A counterpart
  copies the padding as alpha.** An X8R8G8B8 render target read into an
  A8R8G8B8 system-memory surface (and X8B8G8R8 into A8B8G8R8, X1R5G5B5 into
  A1R5G5B5) is accepted, and the read-back copies the bytes, so the
  destination's alpha holds whatever the source's padding holds where D3D9
  reads an X surface's alpha as one. The colour channels are exact. A
  read-back is one blit of the bytes into the destination's memory, and
  forcing alpha would add a render pass into a scratch texture or a CPU pass
  over every pixel of every read-back, the path an application takes for
  each screenshot and the end-to-end harness for every pixel it checks.
  `StretchRect` from an X surface into an A one does write alpha one. No
  conformance site is known to observe it. No knob: an application reading
  such a surface asked for the colour, and a knob would only add a second
  read-back path to keep in step.
- **The fixed-function specular add clamps before fog.** With
  `D3DRS_SPECULARENABLE` on, the interpolated specular colour joins the
  cascade result after the last texture stage, RGB only, and the sum is
  clamped to [0, 1] before fog blends it with the fog colour. wined3d
  (`ffp_varying_specular * specular_enable + ret`) and DXVK
  (`state.current.xyz += in_Color1.xyz;`) both fog the unclamped sum, so a
  fogged pixel whose diffuse and specular add past one comes out brighter
  there; without fog the render target's clamp makes the two agree on a
  normalized target. The clamp follows the colour-sum stage of
  fixed-function hardware, which OpenGL's fixed pipeline specifies as
  clamped to [0, 1] before fog, and World of Warcraft draws fogged scenes
  through this path with the add switched on, so the reference behaviour is
  not adopted on reference agreement alone.
  What Windows draws is not measured, and no site observes it: Wine's suite
  turns the specular add on only in tests that leave fog off. Reopen on a game
  that shows fogged highlights brighter or darker than on Windows. No knob:
  the alternative is a different shader, not a trade.
- **An extended device copies user memory once.** A `pSharedHandle` on a
  single-level system-memory texture or offscreen plain surface names the
  application's pixels, and D3D9Ex makes that memory the surface's own:
  `LockRect` hands back the application's pointer at its packed pitch, and a
  later write to the memory is a write to the surface. Here the pixels are
  copied into the level once at creation and the level keeps the layer's
  staging, so a lock maps the copy at the 4-byte-aligned pitch every other
  system-memory level has. Wrapping the application's memory would give one
  kind of level two backings, one of them owned by the application and freed
  whenever it likes, on every path that reads a system-memory level
  (`UpdateTexture`, `UpdateSurface`, `GetRenderTargetData`, `GetDC`). The
  one title known to pass user memory, Source on its extended path, fills a
  texture this way, uploads it with `UpdateTexture` and lets it go, which a
  copy serves. Writes through the surface, a `GetDC` included, do not reach
  the application's memory either. The `d3d9ex.c/test_user_memory` and
  `d3d9ex.c/test_user_memory_getdc` clusters carry the sites. No knob.
- **An extended device creates a shared index buffer unshared.** A
  `pSharedHandle` slot holding null on a DEFAULT-pool `CreateIndexBuffer`
  asks for a shared buffer, and Windows 7 refuses it with
  `D3DERR_INVALIDCALL`. Here it answers `D3D_OK`, leaves the slot null and
  warns once, as for the other kinds no runtime of the process opens (cube
  and volume textures, vertex buffers, `CreateRenderTarget`,
  `CreateDepthStencilSurface`; `docs/STATUS.md`, "Not implemented yet").
  DXVK answers the same, and no title known here shares a buffer, so a
  refusal would only fail a create whose handle nothing reads. The check,
  `d3d9ex.c/test_shared_handle` 3906, is `todo_wine`, which a run under Wine
  counts as a todo rather than a failure, so the baseline carries no site
  for it. No knob.
- **No occlusion or mode-change status on an extended device.** D3D9Ex answers
  `PresentEx` and `CheckDeviceState` with `S_PRESENT_OCCLUDED` while another
  device holds the display exclusively or the window is covered, and with
  `S_PRESENT_MODE_CHANGED` after a mode change. No exclusive mode is ever
  taken here (the device-loss decision), and a present into a covered window
  already skips the drawable without costing the application anything, so
  there is no state to report. The failure latch the layer keeps
  (`docs/STATUS.md`, device loss) is still reported, in the answers D3D9Ex
  documents: `TestCooperativeLevel` answers `D3D_OK` on an extended device
  whatever the latch holds, as the extended runtime does; `Present`,
  `PresentEx`, the swap chain's `Present`, `CheckDeviceState`, `Reset` and
  `ResetEx` return the latched code, with `E_OUTOFMEMORY` reported as
  `D3DERR_OUTOFVIDEOMEMORY`, since `PresentEx` and `CheckDeviceState` document
  the latter and not the former, and neither reset clears it. The latch stands
  for a frame the layer failed to encode or submit, which no `Reset` repairs,
  and it stays one model for both kinds of device: an extended device keeps
  the code a plain one reports, `D3DERR_DEVICELOST`, which `CheckDeviceState`
  documents as a lost device, and `D3DERR_DEVICEREMOVED`, which would send a
  D3D9Ex application to a new device, is not used. No site observes the latch;
  Wine's suite never fails a frame. The `d3d9ex.c/test_lost_device` cluster
  and `d3d9ex.c/test_wndproc` 2957 carry the occlusion sites. No knob.
- **`D3DPRESENT_*` flags are logged, not honoured.** `D3DPRESENT_DONOTWAIT`
  asks a present to fail with `D3DERR_WASSTILLDRAWING` rather than wait for
  the queue or for the frame-latency bound, which it waits for here, and
  `D3DPRESENT_FORCEIMMEDIATE` to present without waiting for the display;
  both present here as a flagless present would. The overlay flags have no
  overlay to act on. Each flag is logged once. No knob.
- **`GetDisplayModeEx` reports the identity rotation, and the extended mode
  argument is not used.** The display is never rotated by the layer, so the
  identity is what a game can act on. `CreateDeviceEx` and `ResetEx` take a
  `D3DDISPLAYMODEEX` naming the fullscreen mode; `ResetEx` refuses one that
  disagrees with the request as D3D9Ex does, and both then set the mode the
  back buffer names, as `CreateDevice` and `Reset` do, so the mode's refresh
  rate and scanline ordering go unused. No knob.
- **A maximized window's back buffer follows its client rect.** A windowed
  device, plain or extended, on a `WS_MAXIMIZE` window gets a back buffer of
  the window's client rect rather than the size it asked for: the window
  manager sizes a maximized window, as it does a fullscreen one, and a back
  buffer of another size would be scaled into it at every present. Every
  window the `d3d9ex.c` helper `create_window` makes is maximized, as are the
  windows of a few `device.c` tests such as `test_scissor_size` (the
  `device.c` helper is not), so in those tests a request for a smaller back
  buffer reads the window's size, and a probe at a fixed coordinate reads
  another part of the frame. `device.c/test_scissor_size` carries the plain
  sites, and 26 `d3d9ex.c` sites come from the same rule: `test_user_memory`
  872, the ten of `test_reset`, the ten of `test_reset_ex`,
  `test_backbuffer_resize` 4031/4032 and the three of `test_sysmem_draw`. No
  knob.
- **Every back-buffer index of an additional swap chain is one surface.**
  With `BackBufferCount` above one, D3D9 keeps a chain of back buffers that
  `Present` rotates, and `GetBackBuffer` hands back a distinct surface for
  each index. The implicit swap chain does so here, as in DXVK: one texture
  per back buffer and one for the front buffer, rotated at every `Present`
  that flips. A chain from `CreateAdditionalSwapChain` keeps one texture and
  hands back the same surface object for every index, so a game that writes
  one index sees it in all of them, and a `StretchRect` that stretches
  between two of its indices is refused with `D3DERR_INVALIDCALL` as a
  stretch inside one surface, where D3D9 copies it. No tested game is known
  to read an index other than 0 of an additional chain. No conformance site
  observes it. No knob.
- **An extended device's leave undoes a move another thread makes during the
  mode restore.** Leaving fullscreen, D3D9Ex restores the display mode, then
  the window's style and visibility, and leaves its position and size alone;
  wined3d and DXVK do the same with `SWP_NOMOVE | SWP_NOSIZE`. Under Wine on
  macOS the restore can move the window: AppKit keeps a window it still shows
  below the menu bar when the screen changes, and Wine applies that move to
  the Win32 rect whenever the leaving thread processes driver events, which
  it does while the mode change's `WM_DISPLAYCHANGE` broadcast waits for
  other threads' windows. So the rect is read before the mode restore and
  passed to the final `SetWindowPos`, which on Windows is the same rect,
  unless the window's own procedure moved the window during the restore (a
  game answering `WM_DISPLAYCHANGE`, or the driver's move, by placing its
  window): the device's window subclass sees that move arrive inside a call
  to the application's procedure, and the window stays where the application
  put it. What differs from D3D9 is a move the application makes from
  another thread during the restore, which arrives as the driver's does and
  is undone with it. A driver move the thread applies while the
  application's procedure is itself waiting is kept, as before. No
  conformance site observes either; the end-to-end `d3d9ex_reset` tests pin
  the undone move on a hidden and a shown window and the kept move of the
  window's own procedure. No knob.
- **A fullscreen `Reset` that changes nothing leaves the window alone.**
  wined3d writes the window's styles and position in every fullscreen `Reset`.
  Each write sends the window messages and waits for its thread, which hangs
  when another thread calls the `Reset` with the device's lock held and the
  window's thread waits for that lock. The device skips the writes when the
  display mode was left alone and the window already has the styles, the
  visibility and the rect they would give it, and a client area that covers
  the monitor. What differs is what a window procedure installed over the
  device's own after entering fullscreen sees: two pairs of `WM_STYLECHANGING` and `WM_STYLECHANGED`, then
  `WM_WINDOWPOSCHANGING`, `WM_NCCALCSIZE` and `WM_WINDOWPOSCHANGED` with
  wined3d, nothing here. The window's own procedure gets none of them with
  either. No conformance site. The end-to-end `reset_messages` tests pin that
  such a `Reset` on another thread returns. No knob.
- **A queued `GetRenderTargetData` or `GetFrontBufferData` that fails
  after the call answers `D3D_OK`.** A readback into a `D3DPOOL_SYSTEMMEM`
  or `D3DPOOL_SCRATCH` surface, or into a level of a texture in either
  pool, is recorded in the frame and settles when the destination is next
  read, so a game that reads back every frame does not wait for the GPU
  inside the call. What can still fail is decided by the encoder or the
  submission after the call has returned: a source the encoder cannot
  resolve, a destination it cannot wrap in a buffer, a resolve the
  submission declines, a copy whose geometry it refuses, or a submission the
  GPU fails. A synchronous copy would answer `D3DERR_INVALIDCALL` for each
  of those; the queued one has already answered `D3D_OK`, and the
  destination reads what it held before (zeros if nothing had written it),
  with one log line. Every refusal the call can decide itself (a source or
  destination of another device, a locked or DC-held destination, a format
  or extent mismatch, a failed device) still answers at the call. Answering
  every failure there would mean waiting for the GPU in every call, the cost
  the queue removes. No conformance site observes it; `docs/ARCHITECTURE.md`
  ("A readback into system memory rides the frame") has the mechanism. No
  knob.
- **`GetFrontBufferData` on a swap chain that copies reads the back buffer,
  not a front buffer.** A swap chain created with `D3DSWAPEFFECT_COPY`, or
  windowed with `D3DSWAPEFFECT_DISCARD` and one back buffer, keeps one
  back-buffer texture, which the presenter reads into the drawable, and no
  copy of the presented image: once the next frame writes the back buffer,
  that image exists nowhere the layer can read. The front-buffer read is queued
  at the call's place in the frame, so a call after `Present` and before the
  next frame first writes the back buffer returns the presented image, and a
  call after that write returns the frame being drawn. D3D9 returns the
  presented image in both cases. Keeping it would cost a copy of the back
  buffer on every `Present` (by memory bandwidth, about 0.25 ms of GPU time
  at 1080p on an M1) and a texture of its size, for every game on such a
  chain, where no title is known to read the front buffer after drawing into
  the next frame. Every other implicit swap chain flips, as in DXVK: it
  keeps a texture per back buffer and one for the front buffer, rotates
  them at every `Present`, and `GetFrontBufferData` reads the one presented
  last, which holds the presented image until the next `Present`. DXVK reads the
  back buffer the same way for the two chains that copy. No conformance
  site observes it; the end-to-end `render_target` tests pin the read on
  both kinds of chain. No knob.
- **A mixed device draws its software-sized shaders in hardware mode.** A
  mixed vertex processing device keeps the 8192-row vertex float file and
  accepts every shader it holds whichever mode `SetSoftwareVertexProcessing`
  selects, and draws with such a shader in either mode. On Windows a draw in
  hardware mode with a shader naming a register past `c255` fails, and a
  following draw shows the vertex colour rather than the shader's output. A
  game that creates a mixed device and never switches it to software, with
  shaders past `c255`, would otherwise draw nothing with them; refusing
  those draws would also need a per-draw check the hardware path does not
  make. The reference implementations draw them too.
  `visual.c/test_mvp_software_vertex_shaders` 24754 observes it (see its
  cluster below). No knob.
- **D3D8's `CopyRects` between two DEFAULT-pool surfaces is `StretchRect`.**
  Each rectangle goes through D3D9's `StretchRect` at its own size with
  `D3DTEXF_NONE`, which copies on the GPU without a read-back. D3D8 copies
  the bytes between any two video-memory surfaces of one format; a pair
  `StretchRect` refuses (a destination that is no render target) fails
  instead. A CPU round trip through system memory would serve every pair at
  the cost of a GPU stall per call. No knob.
- **D3D8's cubic filters filter linearly.** `D3DTEXF_FLATCUBIC` and
  `D3DTEXF_GAUSSIANCUBIC`, which D3D9 dropped and Metal has no sampler for,
  become `D3DTEXF_LINEAR` (`sampler_value` in `windows/core/src/d3d8.rs`).
  A filter no Metal sampler runs would need the filter written into every
  shader that samples the texture. No knob.
- **D3D8's `D3DRS_ZBIAS` is D3D9's `D3DRS_DEPTHBIAS` at 1/65536 a step.**
  `ZBIAS` is an integer from 0 to 16 whose depth offset each driver chose;
  `DEPTHBIAS` is the offset itself. One step is one unit of a 16-bit depth
  buffer, the format the hardware of D3D8's time drew depth in, and a
  higher `ZBIAS` draws nearer (`zbias_depth_bias`). A game tuned on a driver
  with a coarser step can still see its decals fight; no single scale
  matches every driver. No knob.
- **D3D8's `GetInfo` gathers nothing.** The defined statistics
  (`D3DDEVINFOID_*` 4 and above) answer `S_FALSE`, D3D8's answer for a
  statistic the driver does not gather, and the identifiers below 4, never
  defined, `E_FAIL`. The statistics came from D3D8's debug runtime and
  drivers; gathering them would cost every draw. Warned once. No knob.
- **D3D8's `ResourceManagerDiscardBytes` evicts everything.** It asks for a
  number of bytes back; D3D9's `EvictManagedResources` evicts every managed
  resource, and the device has no partial eviction to call. A managed
  resource evicted early uploads again at its next use, which costs time
  once and nothing else. No knob.
- **D3D8's tessellator declaration tokens are refused.** A declaration with
  `D3DVSD_TESSNORMAL`, `D3DVSD_TESSUV` or a tessellator stream makes
  `CreateVertexShader` answer `D3DERR_INVALIDCALL`, warned once. Those
  tokens feed D3D8's N-patch and RT-patch tessellation, which the D3D9
  device does not implement either ("Legacy remnants" in `docs/STATUS.md`);
  a game that uses them draws its patches through `DrawRectPatch` and
  `DrawTriPatch`, which the device does not draw. No knob.

## Range-fog coverage

`D3DPRASTERCAPS_FOGRANGE` is advertised. Fixed-function computed vertex fog
uses the transformed vertex's distance from the eye when
`D3DRS_RANGEFOGENABLE` is set, including sequential and indexed vertex
blending. Table fog, pretransformed supplied factors and programmable vertex
fog do not use that switch. Ordinary vertex fog keeps its Z-based formula.

`FOGTABLE` and `WFOG` are also advertised, so Wine's table- and range-fog
visual cases run. Table fog evaluates LINEAR, EXP and EXP2 per pixel, using
Z for an orthographic projection and reciprocal rasterizer W otherwise.
It overrides vertex and range fog and preserves output alpha. SM3 shaders
implement their own fog; their draw keys suppress the automatic fog stage.
The end-to-end tests cover that boundary, shader rebinds and stateblocks
without depending on Wine's capability gates.

## Fill-mode coverage

`D3DFILL_WIREFRAME` uses Metal's native triangle-line fill, preserving triangle
culling and the existing triangle-list conversion for fans. `D3DFILL_POINT`
remains unimplemented: Metal exposes solid and line polygon fill only, and the
layer warns once before drawing solid. D3D9 has no fill-mode capability bit.

The upstream `stateblock.c` covers the solid default, stored wireframe value,
and pixel-stateblock membership (`render_state_indices`,
`render_state_default_data_init`, `render_state_test_data_init` and
`render_state_test_init`). It has no visual fill-mode assertion. The end-to-end
suite covers rendered edges and interiors, state transitions and internal
clear triangles; these capabilities do not imply a baseline count reduction.

## Alpha-to-coverage controls

The explicit ATOC and A2M controls work independently of the reported adapter
vendor. ATOC through `ADAPTIVETESS_Y` requires `ALPHATESTENABLE`; A2M1/A2M0
through `POINTSIZE` set and clear an independent latch. Either request enables
coverage on multisampled RT0. Effective coverage replaces the ordinary alpha
test; a single-sampled target restores it. Disabling one request leaves the
other intact. A2M tokens are not advertised as resource formats.

Numeric POINTSIZE writes and RESZ preserve the latch. A2M and RESZ controls
preserve the last numeric point size, while GetRenderState retains the raw
DWORD. ALL and VERTEX state blocks restore both hidden values; PIXEL blocks
restore neither. Recorded blocks retain which components their writes touched
across Capture: refreshing a raw DWORD cannot add or remove latch or numeric
size membership. Reset restores the default numeric size and clears A2M.

This is a compatibility policy for sequences on which the references differ.
WineD3D keeps an independent latch, but retains the ordinary alpha test and
reads control DWORDs as numeric point size. DXVK preserves numeric size for
controls and suppresses alpha testing under coverage, but derives its request
from raw POINTSIZE on selected invalidations. mtld3d combines independent
latch lifetime with preserved numeric size and alpha-test suppression, avoiding
behavior that depends on which later state update refreshed a cached request.
Complete native AMD behavior for these mixed sequences has not been measured.
The local sequence tests define this policy; Wine's AMD visual branch covers
only enable, disable and VERTEX-state-block restoration.

## Fetch4 state-block membership

The Fetch4 latch that `D3DSAMP_MIPMAPLODBIAS` GET4 and GET1 commands set and
clear is a hidden component of the sampler state, beside the raw DWORD that
`GetSamplerState` returns. ALL and PIXEL state blocks capture and restore the
latch of every pixel sampler with the raw value; VERTEX blocks restore
neither. Recorded blocks follow the A2M rule: a recorded GET4 or GET1 carries
the latch, which a Capture refreshes from the device, while a recorded numeric
bias carries none, and a Capture cannot add it. Reset clears the latch.

This is a compatibility policy. Wine has no Fetch4. DXVK captures only the raw
DWORD and decodes it again on Apply, so a block captured while a numeric bias
follows GET4 does not restore the latch there. mtld3d restores the latch the
block saw, for the same reason as the A2M latch: the result does not depend on
which bias write came last. Native AMD behavior for these sequences has not
been measured; `samplers.rs` defines the policy.

## Dynamic depth texture coverage

Wine's resource-access test creates a DEFAULT-pool, `D3DUSAGE_DYNAMIC` depth
texture and uses the plain texture probe to derive the expected HRESULT.
Dynamic D16, D24X8 and D24S8 2D textures now support packed locks and explicit
mip chains.
Dynamic D32 and legacy, lockable or vendor formats remain unavailable. Depth
attachments with DYNAMIC, CPU pools, plain depth surfaces, depth cubes and
volumes remain unavailable. AUTOGENMIPMAP queries return NOAUTOGEN and
creation falls back to one level, without enabling automatic generation.

RESZ into a dynamic destination copies depth and the common stencil plane,
using sample zero for multisampled sources. A depth-only source preserves
the destination stencil. This follows DXVK's common-aspect ResolveZ contract
and Wine's plane copy behavior; native AMD documentation only establishes
depth sample zero. Scaled attachments are resampled on the GPU into the
logical-sized destination. Readback and packing wait until a preservation
or READONLY lock needs the GPU-authoritative bytes; a whole DISCARD skips
that readback and versions any destination still named by pending work.
The readback counts as the level's initial upload, so a READONLY lock of a
level only the GPU wrote publishes nothing and the texture keeps the
transferred depth rather than its packed code.

A multisampled RESZ into any other destination, and a depth-to-depth
`StretchRect` out of a multisampled surface, take the same transfer: sample
zero of depth and of the common stencil plane, written by compute and blit
work. Neither uses a render-pass depth resolve, whose destination a
paravirtual device can leave reading what an earlier pass stored there
(resz_test 17872 and 18010 read the INTZ's clear through one). Every transfer
lands a clear still waiting for a pass first, so a `Clear` issued just before
it is what it reads.

Both architectures and both variants pass device.c:13854.

## Managed 2D dirty publication coverage

Managed 2D textures retain their sampled image after a NO_DIRTY_UPDATE lock
(19358/19365) until an explicit publication. AddDirtyRect publishes its region
across the application mip levels (19380), using the existing partial-upload
path. Initial contents and eviction still publish the CPU image. READONLY
adds no publication after initialization.

The earlier eager-publication rationale no longer applies to this path.
Separate policies remain: mip staging is independently allocated, dirty
rectangles union to one bounding box per mip, and overlapping partial locks
may modify bytes an earlier queued upload still reads. This change neither
adds exact disjoint-region tracking nor changes that partial-lock policy.

Sites 19358, 19365 and 19380 pass on both architectures in the native and
scale variants.

## Premultiplied texture-alpha blending

`BLENDTEXTUREALPHAPM` is advertised and emits
`saturate(arg1 + arg2 * (1 - texture_alpha))` for color and alpha operations.
Wine's `visual.c/texop_test` exercises its previously skipped row. The direct
E2E also checks implicit texture-alpha use with nontexture arguments,
argument modifiers and saturation before a following texture stage.

An implicit-only missing texture uses zero alpha, following the native
observation recorded in DXVK commit `0b49a39896f25896b83ed01c0609393dfc3bb85c`.
This is a reference choice, not a new native measurement: Wine's D3D9 GL
dummy texture uses alpha one. The ordinary `BLENDTEXTUREALPHA` follows the
same rule, so with no texture bound and no argument naming it the stage
yields its second argument, for colour and alpha alike; wined3d yields the
first.

## A colour operation that names a missing texture

A stage without a texture whose colour operation reads `D3DTA_TEXTURE` as an
argument ends the cascade as `D3DTOP_DISABLE` does: the result is CURRENT, and
neither its alpha operation nor a later stage runs. WARP, the reference
rasterizer and DXVK do so. wined3d turns the operation into
`SELECTARG1(CURRENT)` (`is_invalid_op`) and goes on. Only an argument the
operation reads counts. The blends by the texture alpha above do not end the
cascade, and neither does an alpha operation that names the texture, which
selects CURRENT. The rule is part of the canonical shader key
(`FfPsKey::active_stages`), so both emitters follow it. No row of
test_texture_blending has such a stage.

## Fixed-function bump-environment mapping

`D3DTOP_BUMPENVMAP` and `D3DTOP_BUMPENVMAPLUMINANCE` are advertised. A
stage N whose colour operation is one of them writes no register, colour or
alpha, CURRENT or TEMP. Its texel `(du, dv)` displaces stage N+1's lookup:
the coordinate is divided by its `w` first when stage N+1 is projected, and
then `xy += (m00 du + m10 dv, m01 du + m11 dv)`. The luminance variant then
scales all four channels of stage N+1's sample by
`saturate(l * lscale + loffset)`, `l` being the bump texel's third channel.
The matrix and the luminance terms are stage N's own (`bump_env[2N]` and
`bump_env[2N + 1]` of the slot-12 uniform the SM1 bump instructions also
read), where `texbem` reads its destination stage's. A bump stage that is
itself displaced changes nothing, so the stage behind it samples at its own
coordinate and unscaled, and of a row the first, the third and so on displace,
as WARP and the reference rasterizer do. A bump stage without a texture does
not count as one that displaces. WARP counts it; the reference rasterizer has
no answer, since it ends the cascade there. A bump stage
that is the last active stage, or whose next stage samples nothing, samples
nothing either. The shader key gains no field:
`FfStage::color_op` already carries both values, so `build_ps_key`,
`sampled_stage_mask` and `constant_rows` are unchanged, and a key whose
active stages name no bump operation in either the colour or the alpha role
emits byte-identical MSL. The draw binds the uniform for a fixed-function
shader whenever any stage's raw `COLOROP` names a bump operation
(`FixedPsSource::bump_env`), a superset of the shaders that read it.

These are reference choices where the references differ or say nothing:

- The displacement moves `xy` only, after the projective divide, for every
  destination kind: 2D, cube, volume, depth compare, raw depth and Fetch4.
  wined3d's GLSL fixed-function path also adds the `u` offset to `z` for an
  unprojected lookup (`ret = ffp_texcoord + ret.xyxy`) and replaces `z` with
  `w` for a projected one, which disagrees with its own `texbem`; DXVK's
  fixed-function path, both of its `texbem` translators and the documented
  formula move `xy` alone. No native result exists for a cube or volume
  destination, and no Wine row binds one.
- Luminance scales all four channels, as wined3d's fixed-function path does
  (`tex *= clamp(...)`). The SM1 `texbeml` keeps scaling colour alone.
- The bump stage evaluates neither its alpha operation nor its result
  argument. visual.c:22959 and :23106 expect the alpha CURRENT had, and
  :23209 expects TEMP to keep an earlier stage's value, which is what
  wined3d emits by skipping both operations of a bump stage; DXVK's alpha
  handling disagrees with :22959. A bump operation in the alpha role under
  another colour operation keeps the register's alpha, as wined3d emits
  nothing for it.
- An unbound bump stage whose argument names `D3DTA_TEXTURE` ends the cascade,
  as the reference rasterizer does. WARP gives zero there, DXVK goes on with a
  zero texel, and wined3d selects CURRENT with the stage's own alpha. One whose
  arguments name no texture reads a zero texel: no displacement, and a
  luminance of `saturate(loffset)`. DXVK also evaluates the alpha operation
  against a zero sample, which shows only with a TEMP result or an alpha
  operation reading the texture.
- `D3DUSAGE_QUERY_LEGACYBUMPMAP` answers yes for V8U8, V16U16 and Q8W8V8U8
  2D textures: wined3d's `WINED3D_FORMAT_ATTR_BUMPMAP` set (utils.c) cut to
  the formats mtld3d maps, since L6V5U5 and X8L8V8U8 are not creatable.

fixed_function_bumpmap_test now runs its displacement half, the eight
assertions at visual.c:10355 to :10369. Its luminance half still skips at
visual.c:10384, because it needs an L6V5U5 texture. The twelve BUMPENVMAP
rows of test_texture_blending run as well.

## Fixed-function MULTIPLYADD and LERP

`D3DTOP_MULTIPLYADD` and `D3DTOP_LERP` are advertised, on D3D9 and through
the shared caps on D3D8. Their third argument is `D3DTSS_COLORARG0` or
`D3DTSS_ALPHAARG0`, resolved with the same sources and modifiers as ARG1 and
ARG2:

- MULTIPLYADD emits `saturate(arg1 * arg2 + arg0)`.
- LERP emits `arg0 * arg1 + (1 - arg0) * arg2` per channel, unclamped, as
  wined3d's `mix(arg2, arg1, arg0)` and DXVK's do.
- An unbound stage whose ARG0 names `D3DTA_TEXTURE` ends the cascade like one
  whose ARG1 or ARG2 does, since these two operations read it.
- `FfStage` packs ARG0 into bits no other field uses (the upper six bits of
  its flags byte and the top two bits of each ARG2) and only for these two
  operations, so every other stage setup keeps its key bytes and its MSL.

texop_test's MULTIPLYADD and LERP rows (0x00ff3300 and 0x00003333) no
longer skip at visual.c:12818 on the d3d9 legs or at d3d8/visual.c:3311 in
the `d3d8-visual` subtest of the i686 leg. A failing row shows as a
new site at visual.c:12835 or d3d8/visual.c:3328.

## What the baseline records — and where classes live

Each datum has exactly one authoritative home, split by who writes it:

- **`baseline.txt` (machine-owned)** records the current *results*: for each
  `(arch, subtest)`, the crash bit plus every failing assertion as a
  `<file>.c:<line>` site with a hit count. No classifications — the file is
  freely rewritten by `make conformance-baseline` without ever touching prose.

  ```
  [i686/device] crash=0
    device.c:125 count=28
    ...
  ```

- **This document (human-owned)** records *why* each site fails: the
  per-cluster section below declares every site's classification as a
  `<line>=<class>` token on a `Sites:` line, next to the rationale prose.
  The runner loads classes from here (for the flaky/ceiling tolerances and
  untriaged reporting); a unit test in the runner crate fails `make test` unless the
  two files cover exactly the same sites — so a new baseline site stays loud
  until someone writes its rationale, and a fixed site's prose must be
  removed rather than lingering as history.

Per-site granularity is what makes the score actionable: the 74 `device`
failures, for instance, are really three source lines hit repeatedly in a loop,
not 74 distinct defects. Recording the location (not just a total) means a fixed
bug and a new regression can no longer net out to the same number and hide each
other.

`make conformance-baseline` re-records `baseline.txt` and prints exactly which
sites are new (add them to a cluster below, with a rationale) and which were
dropped (delete their tokens and trim the prose). A new build of the tests
renumbers source lines, so moving `WINE_RELEASE` to another release is a
re-baseline of every section with the `Sites:` tokens here renumbered in the
same change. The runner's refusal of tests of another version compares the
header with the Wine version the tests came from (The legs, above), so a
gating run refuses the new release's tests from the moment the pin moves
until the re-record writes their version into the header.

## Classification tags

Each failing site carries one tag. The tag is a deterministic property of the
divergence's NATURE — never of fixability, difficulty, or in-game value (a
hard-to-fix or low-value defect is still `real`):

- **`real`** — a genuine defect we intend to fix: our output/behavior is wrong
  and no deliberate design rationale covers the divergence. A mixed line (any
  intend-to-fix component alongside by-design assertions) is `real`, with the
  remainder explained in prose.
- **`caps`** — the failure exists only because the test assumes a capability we
  deliberately don't advertise, AND our actual behavior is the conformant
  response for a device without that capability (correct pixels, or the
  spec-correct rejection). A cap-*respecting* test simply passes and never
  lands here; `caps` covers cap-*blind* assertions (Wine's tests assume caps
  that real desktop drivers always have) and escapes offered only under
  `broken()`, which the runner does not honor. If our response to the missing
  capability is itself non-conformant, the site is `real`.
- **`expected`** — we deliberately do not implement this and intend to keep it
  that way, for a positive, documented reason: a scope decision (device loss,
  desktop mode switching, the D3D9-on-D3D12 bridge — see below), a kept perf
  tradeoff (the TBDR depth-store elision, buffer-rename over stalls), or an
  accepted platform limitation (Metal's 0xffff primitive restart, GPU-defined
  NaN encodings). "We don't want to fix it" or "the fix is invasive" is not a
  rationale — without a positive reason to keep the divergence, the site is
  `real`.
- **`flaky`** — environmental/non-deterministic (display config, Retina scale,
  macdrv window-manager timing). Count changes in either direction never gate.
  Tag reactively — only once a flutter actually trips the gate — and pin the
  HIGHER observed count so a flutter back up is not a false regression.
- **`ceiling`**: the pinned count is a MAXIMUM, not an exact value, in two
  cases. First, the same baseline serves environments where the site
  legitimately reads lower (a CI runner's virtual display accepts the mode
  changes this machine's macdrv rejects, so the desktop-mode sites read zero
  there; the fetch4 counts wobble with the attached display). Second, the
  site's count flaps below the pin on one environment, and only a read above
  the pin would mean something (test_wndproc 4315, and 4298/4324/4325).
  Reading below the pin is tolerated and does not demand a re-record; reading
  above it gates like any regression. The tag adds only that tolerance; the
  divergence's nature stays in the cluster prose. Like `flaky` it is assigned
  reactively, from a measured cross-environment delta or after the flap
  tripped the gate, never speculatively. For a flapping site, choose
  `ceiling` over `flaky` when a count above the highest observed one would
  be a real failure (for instance every iteration of a loop failing), and
  `flaky` only when the count carries no meaning in either direction.
- **`crash`** — a site attributed to a crash/abort path.
- **`untriaged`** — an explicit placeholder for a site a human has not yet
  triaged. Normally untriaged means *absent from this document* (the sync test
  stays red until prose exists); writing `=untriaged` is the escape hatch for
  landing a re-baseline before the triage is done — the runner still flags it
  on every run.

The counts are the signal, not a target of zero. Wine's `todo_wine`/`broken()`
annotations are tuned for a real-GPU driver, not for us, so a raw failure is
not necessarily a real defect — the classification is what turns the number into
something actionable. Note that when a subtest crashes, the counts cover only the
failures reached *before* the crash truncated the run.

## Per-cluster classification

This section is the authoritative home of every failing site's classification
and rationale, grouped by enclosing Wine test function. The classes exist only
here (`baseline.txt` holds counts); the runner loads them at gate time, and a
unit test in the runner crate fails if any baseline site has no `Sites:` entry
below, any entry names a site that no longer fails, or a site is declared
twice. A second test recounts those tokens against the "Current
classifications" sentence below and fails with the sentence to copy in when
they disagree. When a re-baseline adds or removes sites, update the matching
cluster block (and its rationale) in the same commit.

Line numbers refer to the build of the tests the baseline header names,
Wine 12.0-rc3's (`wine-12.0-rc3-240-gc8d00efb0e`, v0.9.2's), including the
dated notes below, which were renumbered from Wine 11.0's, then Wine
11.19's, Wine 11.20's and Wine 11.21's lines with the rest; a note's
"from <line> to <line>" pair keeps the lines of the two builds it compares.
(2026-10-18: the
header moved from `wine-11.19-17-ge2e42653b41`, arm64-11.19-1's, to
arm64-11.19-2's without a re-record: the two Wine commits differ only in
winebuild, and `dlls/d3d9/tests` is the same in both, so every site and count
holds.) A
`Sites:` line lists every baseline site of the cluster as `<line>=<class>`;
prose explains why. One source line can fire many assertions and can mix
sub-causes — a `real` line may carry a by-design remainder (noted in prose),
per the mixed-site rule: if any intend-to-fix component remains on a line,
the line is `real`.

Audit provenance: every cluster below was re-derived on 2026-07-20 from the
Wine test source, the raw actual-vs-expected failure messages
(`MTLD3D_CONFORMANCE_RAW_DIR`), and the implementation — independently
re-checked before retagging. The `d3d8/` clusters were derived the same
way, from `dlls/d3d8/tests` of the pinned release's Wine.
Current classifications, counted from the `Sites:` tokens below: 0 `real`,
212 `expected`, 0 `caps`, 6 `ceiling`, 4 `flaky`, 0 `untriaged`, 222 unique
sites in all.
The 2026-07-20 audit recorded every subtest-leg of Wine 11.0's tests
`crash=0`; on Wine 11.19's tests some record `crash=1`, as the
2026-10-18 note below says, and Wine 11.20's, 11.21's, 12.0-rc1's,
12.0-rc2's and 12.0-rc3's tests kept them until the i686 `d3d9.dll` got the
byte sequence the next note names. Every key records `crash=0` since.
(`test_device_vtbl_initialization_assembly_hook` 15399 left `i686` and
`i686+scale`, and both `device` legs went from `crash=1` to `crash=0`. The
test scans the loaded i386 `d3d9.dll` for the byte sequence of wined3d's
device constructor and takes the device's vtable out of it, as a game's
online client does. The i686 build carries that sequence as constant data
(`windows/d3d9/src/platform/win32/vtable_marker.rs`). The test's checks
behind that line, which ran for the first time then, pass.)
(The header moved from `wine-12.0-rc3-233-g6de300c5ae`, v0.9.1's, to
`wine-12.0-rc3-240-gc8d00efb0e`, v0.9.2's. `dlls/d3d9/tests`,
`dlls/d3d8/tests` and `include/wine/test.h` are the same in both, so no
`Sites:` token moves. Recorded locally on an Apple Silicon machine under
v0.9.2's own Wine with its test binaries, on the four keys, with no new site
on any key. The flaky and ceiling pins kept their values: test_wndproc 4471
and 4476 and test_cursor_clipping 14946 read 0 on every key, and test_fetch4
15786 read 3, all tolerated. Every other site read its old count on every
key.)
(The header moved from `wine-12.0-rc3-185-g5f1357d9069`, v0.9.0's, to
`wine-12.0-rc3-233-g6de300c5ae`, v0.9.1's. `dlls/d3d9/tests` and
`dlls/d3d8/tests` are the same in both, so no `Sites:` token moves. Recorded
locally on an Apple Silicon machine under v0.9.1's own Wine with its test
binaries, on the four keys, with no new site on any key. The flaky and
ceiling pins kept their values: test_wndproc 4471 and 4476 and
test_cursor_clipping 14946 read 0 on every key, and test_fetch4 15786 read
3, all tolerated. Every other site read its old count on every key.)
(The header moved from `wine-12.0-rc2-99-gba2c1c0c41e`, v0.8.1's, to
`wine-12.0-rc3-185-g5f1357d9069`, v0.9.0's. `dlls/d3d9/tests` is the same in
both, and `dlls/d3d8/tests` only loses the generated block of test-selection
macros before each `START_TEST`, so no `Sites:` token moves. Recorded locally
on an Apple Silicon machine under v0.9.0's own Wine with its test binaries, on
the four keys, with no new site on any key. `init_d3d9on12_modules` 15146 left
`i686` and `i686+scale`, since v0.9.0 ships no i386 d3d12.dll; a second run of
both keys read 0 again. The flaky and ceiling pins kept their values:
test_wndproc 4471 and 4476 and test_cursor_clipping 14946 read 0 on every key,
and test_fetch4 15786 read 3, all tolerated. Every other site read its old
count on every key.)
(v0.8.1 carries the same Wine as v0.8.0, `wine-12.0-rc2-99-gba2c1c0c41e`,
so its tests come from the same source, the header stays and no `Sites:`
token moves. The four keys were recorded again on an Apple Silicon machine
under v0.8.1's own Wine with its test binaries, with no new site on any key.
The flaky and ceiling pins kept their values: test_wndproc 4471 and 4476 and
test_cursor_clipping 14946 read 0 on every key, and test_fetch4 15786 read
3, all tolerated. Every other site read its old count on every key.)
(The header moved from `wine-12.0-rc1-76-gaf7a71d352`, v0.7.0's, to
`wine-12.0-rc2-99-gba2c1c0c41e`, v0.8.0's. Every site of every key carried
over on its old line, with no new site on any key, so no `Sites:` token
moves. Recorded locally on an Apple Silicon machine under v0.8.0's own Wine
with its test binaries, on the four keys and with `d3d8.dll` loading from
the `d3d8` family's mtld3d tree on `i686`, as before. The flaky and ceiling
pins kept their values: test_wndproc 4471 and 4476 and
test_cursor_clipping 14946 read 0 on every key, and test_fetch4 15786 read
3, all tolerated. Every other site read its old count on every key.)
(The header moved from `wine-12.0-rc1-67-g3fa2e261af`, v0.6.0's, to
`wine-12.0-rc1-76-gaf7a71d352`, v0.7.0's. `dlls/d3d9/tests` is the same in
both, and `dlls/d3d8/tests` only gains a generated block of test-selection
macros before each `START_TEST`, so no site moves. Recorded locally on an
Apple Silicon machine under v0.7.0's own Wine with its test binaries: the
arm64 Wine's keys (`i686`, `x86_64` and their `+scale` forms), with
`d3d8.dll` loading from the `d3d8` family's mtld3d tree on `i686`.
The flaky and ceiling pins kept their values: test_wndproc 4471 and 4476
and test_cursor_clipping 14946 read 0 on every key, and test_fetch4 15786
read 3, all tolerated. Every other site read its old count on every key.)
(Every leg moved to Wine 12.0-rc1's tests, `wine-12.0-rc1-67-g3fa2e261af`,
the build v0.6.0 of athei/mach9 publishes. Against Wine 11.21's,
`dlls/d3d9/tests` only gains lines: `device.c` and `stateblock.c` are
unchanged. `visual.c` gains `test_clear_oversized_viewport` after 1662 (32
lines), sRGB resolve checks in `test_multisample_stretch_rect` after 4501
(12) and 4660 (56), `test_managed_evict` and `test_shader_reset` after 27514
(136) and `test_map_partial_range` after 29258 (127), so its sites move 32,
44, 100, 236 or 363 lines later; `d3d9ex.c` gains `test_shared_handle`
after 3847 (106), so its sites from there on move 106 lines later. The new
tests add one site on every key, `test_map_partial_range` 29610,
`expected`; `test_shared_handle` passes since an extended device creates
shared resources (#1350). The other new tests pass. Recorded locally on an
Apple Silicon machine under v0.6.0's own Wine with its test binaries: the
arm64 Wine's keys (`i686`, `x86_64`
and their `+scale` forms). Every other site reads its Wine 11.21 count at
its new line. The flaky and ceiling pins kept their values: test_wndproc
4471 and 4476 and test_cursor_clipping 14946 read 0 on every key, and
test_fetch4 15786 read 3, all tolerated.)
(2026-11-20: every leg moved to Wine 11.21's tests, the build v0.4.0 of
athei/mach9 (formerly wine-build) publishes. Against Wine 11.20's,
`dlls/d3d9/tests` changes only `device.c`: `test_present_destroyed_window`
adds 42 lines before `test_window_position` and one call in `START_TEST`,
so every device.c site from 14963 to `START_TEST` (old 15374) moves 42
lines later, `test_window_position` from 15039 to 15081,
`init_d3d9on12_modules` from 15104 to 15146, `test_d3d9on12` from 15176 to
15218 and `test_device_vtbl_initialization_assembly_hook` from 15357 to
15399, and no other site moves. The new test presents, destroys the
device window and presents three more times, and passes on every key
recorded here. Recorded locally on an Apple Silicon machine, twice, with
the release's own test binaries: the arm64 Wine's keys (`i686`,
`x86_64` and their `+scale` forms). The two runs read the same sites at the
same counts, and the keys hold every earlier count at its new line. The
flaky and ceiling pins kept their values: test_wndproc 4471 and 4476 and
test_cursor_clipping 14946 read 0 on every key recorded here, and
test_fetch4 15786 read 3, all tolerated.)
(2026-10-25: the fixed-function `D3DTSS_TCI_SPHEREMAP` texgen divides by
`m = 2 * length(R + (0, 0, -1))`, so `test_generated_texcoords` 29398 left
every key and its cluster left this document. Linear table fog with
`D3DRS_FOGSTART` equal to `D3DRS_FOGEND` is a step at the end, a depth
below it unfogged and one at or above it fully fogged, so
`fog_special_test` 18490 left every key and its cluster went too; vertex
fog with an equal start and end still fogs everything, which its cases 0 to
3 check. The two sites were removed from every section by hand, and the
edit was checked against a local re-record on an Apple Silicon machine,
which read neither site and differed from the edit only in the header's
tests build and in the flaky and ceiling pins, both kept as they were. The
`+scale` re-records read both sites at zero, the fog probes included, ten
pixels either side of the step.)
(2026-10-25: `CreateDevice`, `CreateDeviceEx`, `CreateAdditionalSwapChain`,
`Reset` and `ResetEx` refuse `D3DPRESENTFLAG_LOCKABLE_BACKBUFFER` with a
multisampled back buffer, and a plain device's refused `Reset` leaves it
needing another, so test_lockable_backbuffer 13133, 13136 and 13141 and
test_swapchain_multisample_reset 13288 and 13290 pass and both clusters left
this document. The arm64 Wine's keys were recorded locally on an Apple
Silicon machine and moved by those five sites alone; the re-record's drop of
the flaky test_wndproc 4471 and 4476 and its lower test_fetch4 15786 reads
were not taken, as their clusters say.)
(2026-10-24: a 32-bit device sets the creating thread's x87 control word
to single precision, round to nearest and every exception masked, unless
`D3DCREATE_FPU_PRESERVE` is passed, as D3D9 does, so test_fpu_setup 5037
and 5047 left every i686 key and the cluster left this document. The 64-bit
legs never carried them: a 64-bit device leaves the word alone, which is
what those checks expect.)
(2026-10-24: every leg moved to Wine 11.20's tests, the build arm64-11.20-1
publishes. Against Wine 11.19's, `dlls/d3d9/tests` changes only `visual.c`:
`test_fog` gains ten lines and `test_texture_transform_flags` loses one, so
the two sites after them move nine lines later, test_generated_texcoords
from 29153 to 29162 and test_blit_format_conversion from 29210 to 29219,
and no other site moves. Three `todo_wine` marks go, or no longer apply to
us: the one on the `fog_special_test` check of the unfogged side, the one on
the `test_fog` checks of the fixed-function table fog under an orthogonal
projection, which now covers only an adapter of vendor 0x10de and device
0x0041, and the one on the `test_texture_transform_flags` check of a
projected `D3DTTFF_COUNT1` coordinate. The runner counts a failure inside a
todo block apart and never gates on it, so the first adds
`fog_special_test` 18490, `real`, at four on every key; the checks
under the other two pass. A `stretchrect_test` check whose `==` bound
tighter than its `?:` now compares what it meant to and passes for the
runner: on tests 7, 9, 15, 17, 23, 25 and 31 it is still under
`todo_wine_if` and prints `Test succeeded inside todo block`, which the
runner does not count. The pin move also brings a loadable d3d12.dll (from
arm64-11.19-3 on), so `init_d3d9on12_modules` 15146 reads 1 on every key.
Recorded locally on an Apple Silicon machine: the arm64 Wine's keys
(`i686`, `x86_64` and their `+scale` forms) under arm64-11.20-1. The
flaky and ceiling pins kept their values: test_wndproc 4471 and 4476 read 0
on every key recorded here, and test_fetch4 15786 read 3 to 9, all
tolerated.)
(2026-10-18: every leg moved to Wine 11.19's tests, and every section was
recorded against them; the `Sites:` tokens and the line numbers in the
prose moved with the source. The 11.19 tests add seven sites in four
clusters: the six `real` ones of `test_lockable_backbuffer`,
`test_swapchain_multisample_reset` and `test_generated_texcoords`, and the
`expected` 15399 of `test_device_vtbl_initialization_assembly_hook`. One of
them ends its subtest in a fault, so every i686 `device` leg records
`crash=1`; it is the subtest's last test. The
desktop-mode `ceiling` pins of `test_reset`, `test_mode_change`,
`test_cursor_clipping` and test_wndproc 4157/4227, which read zero, left the
baseline. test_fetch4 15786 read lower in every recording of that day, 3 to
9 where 13 to 17 were pinned; its cluster keeps the higher pins, so the
earlier values were put back on every key.)
(2026-10-07: with D3D9Ex implemented the `d3d9ex` subtest creates its
extended devices and runs every test, adding the same 64 sites, 63
`expected` and 1 `caps`, on every leg. The site set held over 20 isolated
runs per architecture with no crash.)
(2026-10-05: test_wndproc 4298 moved from `expected` to `ceiling`; the
cluster says why.)
(2026-09-05: the `scale` legs added 32
visual.c sites in eleven clusters, every one `expected` for the one reason
"The scaled leg" below gives; they carry no device.c site of their own since
#408. The `resz_test` site they also carried, 18094, was `real` and is fixed:
a lockable render target created at the reported back-buffer size declined the
scale while the depth-stencil bound with it took it, issue #407.)
(2026-08-27: device.c:15146 moved from `expected` to `ceiling`, it fires
only where the Wine build ships a loadable d3d12.dll; the SRGBTEXTURE decode
landing the same day changed no site counts: the newly-running
`srgbtexture_test` passes. 2026-08-28: honouring
`D3DCREATE_NOWINDOWCHANGES` dropped test_window_style 5211, and test_wndproc
4547 was re-derived from the raw capture and corrected from `real` to
`expected`. Multisampling then moved the counts in both directions. Four
`device.c/test_reset` sites now pass, because a fullscreen `Reset` with a
zeroed `D3DPRESENT_PARAMETERS` is rejected for its `D3DFMT_UNKNOWN`
back-buffer format. Seven `visual.c` tests stopped skipping (every one of
them gates on `CheckDeviceMultiSampleType`) and five of the seven pass
outright; the clusters below cover what the other two and the tests they
unblocked leave failing. The four `real` sites they added are since fixed,
test_multisample_get_front_buffer_data 17327 and 17329 by the system-memory
read-back destinations and resz_test 17872 and 18010 by the RESZ depth
resolve, and multisampled_depth_buffer_test 17624 went with them once the
depth-to-depth `StretchRect` resolved a multisampled source, so its cluster
leaves this document too. 2026-09-06: a fullscreen `Reset` that names another
device window hands the session over instead of giving the old window back,
so test_device_window_reset 5964 passes and that cluster leaves the document
as well; retargeting the Metal layer and the cursor subclass onto that window
in the same `Reset` then added 5971 and 5974, the same window-procedure
decision test_wndproc already records, and the cluster comes back for them.
2026-09-24: both multisampled depth resolves (RESZ and the depth-to-depth
`StretchRect`) copy through a depth transfer instead of a render pass with a
depth resolve attachment, so a paravirtual device's resolve fault no longer
reaches multisampled_depth_buffer_test.) Only two tags change what the gate
tolerates:
`flaky` (count changes in either direction) and `ceiling` (reads below the
pin). Every other tag is documentation, so a correction between `real`,
`expected` and `caps` is never a gate change.

#### Desktop mode switching, and how fullscreen honors the requested size

A fullscreen device takes the window borderless at the mode's size, sets the
display mode the app asked for through user32, as native does, and covers
the monitor in that mode. The mode-set is meant to stay virtual: with Wine's
`EmulateModeset` on (compatdb's built-in `emulate_modeset` rule sets it in
every process from Mach9 v0.8.0 on, which the harness requires, and the
launcher sets it) win32u leaves the physical display alone, answers the
desktop mode, `GetSystemMetrics`, `GetMonitorInfo`, the client rect and
every mouse coordinate in the mode, and scales the window onto the physical
monitor; without it the mac driver would hand the change to
`CGDisplaySetDisplayMode` and switch the whole desktop. Before the mode-set
the device activates the focus window, as native does, which raises it to the
top of the windows that are not topmost (test_wndproc 4203). It never makes
the window topmost: raising the window to the topmost level deadlocks winemac
(see test_window_style 5216).

The mode list `EnumAdapterModes` serves is `EnumDisplaySettingsW`'s at the
desktop's colour depth: every size no larger than the desktop, each at every
refresh rate user32 lists for it, ordered by width, height and refresh rate,
so an enumerated mode is one win32u accepts by construction. On a scaled
desktop, where the desktop is the backing store and larger than the panel,
it also leaves out every size other than the desktop's larger than the
primary display's panel. The CI runner's panel reads 1920x1080 under its
2048x1536 desktop, so there the list leaves out 1600x1200, 1920x1200 and
1920x1280.
`display.maxResolutions` can bound it to the largest sizes; the suite sets no
bound, and a fullscreen request for any mode in the full list is set whether
or not a bounded list carries it. The test binary, being the process's main
module, enumerates the same sizes through its own `EnumDisplaySettingsW`
import, in user32's order rather than the served one (d3d9 redirects it at
load; user32's list is untouched and `ENUM_CURRENT_SETTINGS` passes through),
so a mode the test picks from either list is one user32 accepts. When the app requests one, the
device sets it and the back buffer is that mode; present scales it to the
drawable, which stays at the display's size (MetalFX when enlarging, the same
resample `render.scale` rides). Both halves of the contract then agree with
the size the app rendered for: the default viewport and scissor, the reported
present parameters, the device's and swap chain's `GetDisplayMode`, and the
Win32 metrics and mouse. (Until 2026-08 the back buffer honored the mode under
a monitor-sized window, which kept the D3D9 half right and left mouse input in
monitor space; before that it followed the window and apps that sized their
viewport from their own request rendered into a corner.) A request that
matches no mode user32 accepts still follows the window: native would reject
it, so nothing can depend on it being honored, and the apps that make such
requests (WoW's windowed-to-fullscreen toggle carries its window size) size
their rendering and mouse handling from the window, so the window-sized back
buffer is the assignment that keeps them consistent. We still do not reject
such a request, which is the one `expected` site left in this area.

The focus half follows native too: `WM_ACTIVATEAPP FALSE` puts the registry
mode back and `WM_ACTIVATEAPP TRUE` sets the mode and re-covers the monitor
again; the window is never minimised and the device is never lost.
Window-management assertions rely on two settings for a stable
physical-pixel coordinate space: emulated mode switching, from compatdb's
built-in rule above, and Retina mode, which the harness pins.

The Retina pin is a registry value, and a wineserver session enumerates the
display once, when its desktop starts, and serves that geometry to every
process in it afterwards. The pin therefore only takes effect in a session
that started after it was written, and the session that creates a prefix
predates it by construction, so `configure-test-prefix` ends that session
once the keys are in. Without it the first leg in a fresh prefix runs
against monitor geometry in the point space: `test_window_position` 15081
and `test_reset_fullscreen` 4899 fail outright, and the desktop-mode
`ceiling` sites read 0 because the mode change the test asks for is
accepted, exactly as on the CI runner's virtual display.

Two refinements landed 2026-08 after the CI runner exposed them (its virtual
display accepts the mode changes this machine's macdrv rejects, so the tests
walk further):

- **One source of display truth.** `EnumAdapterModes` /
  `GetAdapterDisplayMode` come from `EnumDisplaySettingsW`, the same view
  win32u validates `ChangeDisplaySettingsW` against and derives
  `GetMonitorInfoW` from, instead of `NSScreen`: the current mode for
  `GetAdapterDisplayMode` (read live, so it follows a mode-set) and the
  enumerated list for `EnumAdapterModes` (so a mode a game picks is one user32
  accepts). On this machine the two views agree
  under the pinned Retina mode; on the runner's virtual display they disagreed
  by exactly 2x (Win32 2048x1536, `NSScreen` 1024x768), which split
  `GetDisplayMode` from the monitor rect (test_get_display_mode 14488/14490)
  and fed the tests modes that user32 then refused. Seeding the list from
  user32 is also what made the tests' own `ChangeDisplaySettingsW` calls
  succeed here (test_wndproc 4157/4227, test_reset 2234-2239,
  test_mode_change), since they pick their mode from `EnumAdapterModes`.
- **The mode contract.** A fullscreen device sets the requested mode
  (2026-08), so the Win32 half of the contract holds: the desktop mode
  follows a create or Reset, `GetSystemMetrics` and the window rect report
  it, and the registry mode comes back when the device loses focus
  (`WM_ACTIVATEAPP FALSE`), leaves fullscreen (windowed `Reset`, final
  release) or the process exits. Where we diverge from native on purpose:
  the mode is set again on `WM_ACTIVATEAPP TRUE` rather than at the app's
  next `Reset`, because the device is never reported lost and so nothing
  would prompt that `Reset` (test_wndproc 4298).

#### The scaled leg

The `scale` legs run every subtest at `render.scale = 0.75`. For the tests'
640x480 device that rasterizes the back buffer, and every render target or
depth buffer the test creates at that size, on a 480x360 grid, and every
pixel the test reads comes back through the readback resolve, a filtered
copy of the render grid up to the reported size (the display path's
`MetalFX` scaler is not used for a readback: it writes an opaque alpha and
takes only a few formats). Every coordinate the suite hands in is converted
between the two spaces on the way in, so a probe several pixels clear of a
colour boundary reads exactly what was rasterized at any scale, which is why
the whole end-to-end suite holds at 0.75. What cannot survive the pair is a
probe within a pixel of a boundary, a one-pixel feature, or a target too
small for any pixel of it to be interior: those read the blend the resolve
leaves, and the tell is a channel at one eighth or seven eighths of the
neighbour (`0x20`, `0xdf`) or within a step of it (`0x04`, `0xfb`). A site
of that shape is `expected`: the space separation is the design, and a probe
on a boundary has no exact answer under a resample. A CPU write into a scaled
target (an `UpdateSurface` into a render-target surface or the back buffer, or
any CPU write into a level of a render-target texture) converts its rect the
same way and resamples only the rows inside it, so a render texel the rect's
reported edge cuts takes the written colour or keeps the old one whole: the
written edge moves by at most half a render texel, and a probe on it is the
same boundary case. A site whose values do not fit that mechanism is `real`,
exactly as on any other leg; the legs carry none today.

### The `real` backlog

None: no failing site is `real` today.

Every failing site is a recorded decision (`expected`), a pin above the
usual read, because the site reads lower on other hardware or flaps below
it here (`ceiling`), or a known flap (`flaky`), each with its
rationale in the per-cluster section below.

The `device` subtest used to die silently inside test_volume_get_container
(a `GetContainer` that answered E_NOINTERFACE with a null container, which
the test then released), and the baseline recorded before the runner learnt
to treat a missing end-of-run summary as a crash carried only the sites
before that point. Every cluster from test_occlusion_query on was
re-triaged when the run first reached its end again.

Vertex streams 1..15 and `SetStreamSourceFreq` instancing are implemented, so
the clusters that used to sit on "single-stream rendering" (stream_test,
fixed_function_decl_test, the stream-1 half of test_sysmem_draw, and the
state-block stream capture in resource_check_data) no longer appear in the
baseline.

### device.c clusters

### device.c/test_wndproc
Sites: 4215=expected
Sites: 4219=expected 4244=expected 4253=expected 4289=expected
Sites: 4294=expected 4298=ceiling 4315=ceiling
Sites: 4336=expected 4416=expected
Sites: 4420=expected 4428=expected 4483=expected 4521=expected 4541=expected
Sites: 4568=expected 4547=expected 4471=flaky
Sites: 4476=flaky

4157/4227, the test's own `ChangeDisplaySettingsW(CDS_FULLSCREEN)` call
before any D3D9 object is involved, pass now that the mode the
test picks from `EnumAdapterModes` is one user32 accepts, and carry no pin.
A fullscreen create activates the focus window as native does, one
`SetWindowPos` to `HWND_TOP` without `SWP_NOACTIVATE` before the window is
styled and shown, so the create's `WM_WINDOWPOSCHANGING`, `WM_ACTIVATE` and
`WM_SETFOCUS` on the focus window (4203) and the focus and foreground
windows read after it (4208/4210) pass in both iterations, the
`D3DCREATE_NOWINDOWCHANGES` one included. The rest of the fullscreen focus
lifecycle we deliberately do not drive: no focus-
window subclass (4219/4568), no WM_* activation/mode message generation
on focus loss, re-activation or mode change
(4244/4289/4315/4336/4521/4541), no focus-window minimize
(4416), device-never-lost TestCooperativeLevel (4253/4294/4420/4483).
4428 expects the window position messages of an `SC_RESTORE` before the
window's own procedure gets the command. The hook has the default procedure
run the restore first, so the `D3DCREATE_NOWINDOWCHANGES` iteration, which
minimizes the window itself, passes. The other one follows from 4416: the
window was never minimized, so its restore changes no position.
4298 (both iterations) expects the desktop still at the registry mode after
the app is re-activated, native leaving the mode-set to the app's next
`Reset`; we set the device's mode again on `WM_ACTIVATEAPP TRUE`, because a
device that is never lost gives the app no reason to `Reset`.
Caveat on 4215: it fails because OUR cursor wndproc subclass replaced the
device window's proc — a deliberate, load-bearing hook we keep (cursor
realization), not a missing feature.

4315 checks the hidden-device-window focus-loss message sequence immediately
after `SetForegroundWindow(GetDesktopWindow())`: `WM_DISPLAYCHANGE` on the
device window, then `WM_ACTIVATEAPP(FALSE)` on the focus window. It runs once
with ordinary creation flags and once with `D3DCREATE_NOWINDOWCHANGES`, so
the assertion can fail at most twice. An unchanged i686 build read one
failure and then two; a clean control also read two. Both count-two raw
captures lack the focus window's `WM_ACTIVATEAPP(FALSE)` in both iterations.
The count-one run has no raw capture, so which iteration differed and why
remain unknown. `ceiling` retains the pin of two while tolerating lower
message-observation counts; unlike `flaky`, it still rejects counts above
the pin. This changes no focus or activation behavior and does not establish
that the message contract is fixed.

4298, 4324 and 4325 moved together under the x86_64 Wine's `i686` key, in
about one of a hundred local i686 device runs, and never under the arm64
Wine: in one iteration 4298 passed, and 4324/4325, the desktop mode read back
after the hidden device window loses focus, failed, so the device read
`4298 2 -> 1`, `4324 0 -> 1` and `4325 0 -> 1`. No run kept a raw capture.
The reading the counts allow, which is conjecture: a deactivation that
macdrv delivers late restores the registry mode before 4298 reads it, the
app is then inactive when the test's `Reset` sets the device's mode again,
and the second `SetForegroundWindow(GetDesktopWindow())` changes no
activation, so no `WM_ACTIVATEAPP(FALSE)` arrives to restore it. 4298 stays
the decision recorded above; `ceiling` keeps its pin of two and tolerates
one. 4324 and 4325 carry no pin: `i686` reads them as zero, so a read
of one there is a new site.

4253/4294/4420/4483 are the kept device-loss divergence, not an unwritten
stub: no exclusive mode is ever taken, so nothing is ever lost, and
`TestCooperativeLevel` answers `D3D_OK` across a focus change. The
transition is detectable (the device window's subclass already handles
`WM_ACTIVATEAPP` for the registry-mode restore), so this is a decision
rather than a gap: reporting a loss that did not happen sends every
fullscreen game through releasing and rebuilding its whole `D3DPOOL_DEFAULT`
working set on each activation change, which costs frame time and risks the
game's own recreate path, for a device that lost nothing. The
`D3DERR_DEVICENOTRESET` half is real and implemented: a failed `Reset`
latches it until one succeeds. Listed under Deliberately not implemented
in `docs/STATUS.md`.

4547 is `expected`, and follows from the same no-modeset decision as the
message sites above. Both mode-change `Reset`s expect the device window to be
moved: `mode_change_messages` and `mode_change_messages_hidden` each start
with a `WM_WINDOWPOSCHANGING` for it, and 4521 and 4541 read `Expected
message 0x46`, the walk stopped on that first entry. A fullscreen
mode-change `Reset` resizes the back buffer, not the window, which already
covers the monitor and keeps covering it, so the device window gets no
position message at all. 4547 reads the `WINDOWPOS` the test's wndproc
captures only when the walk reaches the fifth entry of
`mode_change_messages_hidden`, the second `WM_WINDOWPOSCHANGING`; with the
walk stopped on the first entry the capture stays zeroed and the assertion
compares against a null HWND. `d3d9ex.c` 3203 and 3209 are the same two
reads in the extended copy of the test. Reaching the capture needs the
`Reset` to move the window, which here only a real mode-set would do, so the
line moves only with that decision.

4471/4476 are flaky macdrv window-message timing sites;
mtld3d does not call `SetWindowPos` or `MoveWindow` on those paths. Both are
pinned at one on all four device legs (`i686`, `x86_64` and their
`+scale` forms). They flap there: in the runs of 2026-10-18, 4476 read one
in four of the five native `x86_64` device runs, and at least once on
`x86_64+scale` and `i686+scale`, reading zero only in the runs that
recorded those sections, and 4471 read one once on `i686`. A re-record
that reads them as zero drops the pins, and they are put back by hand: the
tolerance applies only to a site its leg's section holds, so without a pin a
read of one is a new failing site.

### device.c/test_reset

The fullscreen half of this cluster passes since a fullscreen device sets
the requested mode: the request-side assertions (the default viewport
matching the request at 2134/2135 and 2173/2174, `GetPresentParameters`
reporting it at 2188/2190) and the Win32 half (2127/2128, 2180/2181,
2251/2252 reading the mode back from `GetSystemMetrics(SM_CXSCREEN)`).
2235/2238/2239 are the test's own `ChangeDisplaySettingsW` call, before any
D3D9 object is involved; it succeeds now that the mode it picks from
`EnumAdapterModes` is one user32 accepts. All five pass, so the cluster
carries no site.

The fullscreen Resets to a mode user32 rejects (32x32, 801x600) return
INVALIDCALL, for a reason that has nothing to do with the resolution: each
zeroes its whole `D3DPRESENT_PARAMETERS`, so `BackBufferFormat` is
`D3DFMT_UNKNOWN`, which a fullscreen Reset has to reject. The resolution
itself is not validated against the mode list; such a request follows the
window instead.

The windowed API contract in this test passes: Reset rejects an outstanding
app reference to a DEFAULT-pool resource or an implicit surface, and a
failed Reset latches DEVICENOTRESET until one succeeds.

### device.c/test_scissor_size
Sites: 3681=expected 3696=expected

The default scissor rect must equal the back buffer the app asked for, both
after create (3681) and after a Reset (3696). Every window in this test is
created `WS_MAXIMIZE`, and a maximized window is sized by the window manager
rather than the app, so we take its client rect and ignore the requested size
— the same rule as fullscreen, for the same reason. The scissor itself is
correct: it matches the back buffer we actually created.

Note 3696 additionally expects the *full screen* size, while a maximized
window's client rect is the work area (screen minus menu bar and Dock), so
this line would differ even if the create path honoured the request.

### device.c/test_wndproc_windowed
Sites: 4677=expected 4693=expected 4697=expected 4704=expected 4747=expected
Sites: 4770=expected 4774=expected 4781=expected

4697/4774 expect the focus window subclassed in fullscreen (we don't).
The other six expect the device window's wndproc UNCHANGED and fail because
of our cursor subclass, the same deliberate hook as test_wndproc 4215,
kept on purpose (cursor realization is driven from it).

### device.c/test_window_style
Sites: 5216=expected

5216 is `expected`: the fullscreen extended style must carry `WS_EX_TOPMOST`.
We deliberately leave the z-order alone, because raising a window to the
topmost level makes Wine's mac driver re-derive the Cocoa window's level and
parent while holding winemac's per-window lock and hop to the main thread to
do it; a focus event arriving meanwhile re-enters `NtUserSetWindowPos` on
another thread and the process deadlocks. Reproduced in the `visual` subtest.
A borderless window covering the monitor already presents as fullscreen, so
the z-order buys nothing. (5196, the window-rect adoption, now passes.)

5211 passes since `D3DCREATE_NOWINDOWCHANGES` is honoured: a device created
with that flag leaves the device window's style, rect and visibility to the
app, in fullscreen as in windowed mode, so a window the app kept hidden is
still hidden after the fullscreen round trip. The three todo_wine lines that
the flag also covers (5175/5193/5234) now succeed inside their todo blocks,
which the runner does not count.

### device.c/test_mode_change

Desktop display-mode-change lifecycle (`ChangeDisplaySettingsW` success,
`EnumDisplaySettings` reflecting changes/restores, fullscreen window resize).
The whole cluster passes since a fullscreen device sets and restores the
mode and the test's own CDS calls pick a mode user32 accepts.
5548/5550 (the back buffer must keep the size a fullscreen create asked for
across an external mode change) pass because the back buffer honors the
request and never follows the window. 5594/5614/5637/5672/5896 ("Failed to
restore display modes") fail only on a display below 60 Hz under a Wine
without the fix of issue #1183 (upstream Wine, other bundles), where win32u
refuses the modes the test hands back. The test saves each display's
`ENUM_CURRENT_SETTINGS` mode and restores it with
`ChangeDisplaySettingsExW(CDS_UPDATEREGISTRY | CDS_NORESET)`, and win32u
matches that mode, its refresh rate included, against the display's mode
list (`find_display_mode` in `dlls/win32u/sysparams.c`). Under
`EmulateModeset` the list is win32u's own. Upstream it holds every size at
60 Hz, and the display's own rate as well only when it is above 60
(`get_virtual_modes`, the same in Wine 11.0, 11.20 and 12.0-rc1). On a
display below 60 Hz the saved mode is no mode of that list and every
restore returns `DISP_CHANGE_BADMODE`. The condition is the rate winemac
reports, which it truncates to whole hertz and reads as 60 when the display
gives none (`winemac.drv/display.c`): a rate from 2 to 59 is refused (59.94
reads 59), a rate of 60 matches the 60 Hz entries, a rate above 60 is
listed, and `find_display_mode` ignores a requested rate of 1 or 0. So under
such a Wine any display below 60 Hz refuses the restore, such as an external
50 Hz or 59.94 Hz one. The device's own restores pass on such a display
too, since they apply the registry mode without a `DEVMODE`, which win32u
does not match against the list. A Wine defect rather than ours, and
desktop mode switching is out of scope.

Mach9's Wine carries the fix (issue #1183): its `get_virtual_modes` drops
the display's own rate only when it is 0, 1 or 60, so it lists every size at
the display's own rate below 60 Hz too. The saved mode is then a listed one,
the restore passes, and the later `device` tests start on a desktop of the
display's shape. The displays the keys were recorded on run at 60 Hz or
above (a 120 Hz panel lists 60 and 120), where the restore passes under any
Wine, and the baseline lists none of these sites.

A failed restore leaves the mode the test's own `CDS_UPDATEREGISTRY` calls
wrote in the registry, and the session serves it as the desktop to every
later test of the subtest. The test takes that mode from the served list,
which is ordered smallest first, so the rest of the `device` subtest runs on
a desktop of another shape than the display, which is what
`test_cursor_clipping` and `test_window_position` then read.
The runner starts the prefix's session again once the subtest has ended (see
"The test binaries" under Running), so the later subtests start from the
display's own mode.

### device.c/test_device_window_reset
Sites: 5971=expected 5974=expected

Both read the window procedures after a `Reset` that retargets a fullscreen
device from the focus window onto a separate device window: the device
window's must be the application's own (5971) and the focus window's must
still be D3D9's (5974). Native subclasses the focus window and leaves it
there across the retarget. Ours is the cursor subclass, and it follows the
window the device presents into, because that is the window the D3D9 cursor
is realized over and the one whose client area the back buffer follows. Both
halves of that decision are already recorded on test_wndproc 4215/4219/4568
and test_wndproc_windowed 4697/4774: our hook sits on the device window and
never on the focus window. These two sites are the same decision seen through
the retarget, so they move only if the hook moves.

### device.c/test_occlusion_query
Sites: 6776=expected

The >2^32-sample query (65 fullscreen 8192x8192 quads under one query, depth
test off) undercounts because Apple's TBDR hidden-surface removal merges
same-encoder opaque overdraw before fragment processing: the visibility
counter reports the samples that *survive* HSR, not every sample that would
have passed the depth test on an immediate-mode GPU. Proven by
instrumentation, not inferred: the GPU-written slot value itself is short
(our BEGIN..END span is a single slot in a single frame, summed correctly),
the value is always an integer number of 8192-wide quad ROWS (0x1de98f00 =
8192 x 61260; an earlier environment read 0x077a63c0 = 8192 x 15315), and
tile-row-granular partial renders decide how many overdraw layers escape
culling, which is why the number moves between environments. The same test's
single-quad section counts bit-exactly (0x75cf00 = one 3456x2234 quad), so
the machinery is precise whenever HSR has nothing to merge. Counting all
overdraw layers would need an encoder per draw under active queries,
destroying pass batching; the kept optimization is single-encoder pass
batching, so this is `expected`. Real-game occlusion (a bounding box tested
against a populated depth buffer, read as zero/non-zero) is unaffected.

Wine first times 1,000 query BEGIN/END pairs. If that loop takes more than
70 ms, device.c:6702 prints `Tests skipped: Test loop took too long (...)`,
ending with `skipping large query tests.`, and jumps to cleanup before 6776.
A hosted CI run measured 100 ms and took that branch. The scanner recognizes
that exact site and message shape, including the elapsed time above 70 ms,
as evidence that 6776 did not run. The mapping must be reviewed with the
baseline's source locations when Wine changes. The classification remains
`expected` and its count stays pinned at one: `ceiling` would also tolerate
an assertion that ran and passed, which this observation does not establish.

### device.c/test_timestamp_query

No failing sites. The test first creates `TIMESTAMPFREQ` and skips when it
returns `D3DERR_NOTAVAILABLE`, before probing `TIMESTAMP` or
`TIMESTAMPDISJOINT`. That skip establishes no result for either later query.
All three types are unsupported; the end-to-end query test checks each
capability probe and creation against `D3DERR_NOTAVAILABLE`, with EVENT and
OCCLUSION as supported controls.

### device.c/test_lockrect_invalid
Sites: 8660=expected 8678=expected 8697=expected

We PASS the accept-invalid lock checks (the `broken()`-guarded Win7 reject
alternative is not what we take). These offset assertions then compare our
returned pointer against blind `top*pitch + left*bpp` arithmetic on the
invalid rect. `parse_rect` clamps invalid rects (negatives to 0,
inverted/zero-area to the full mip), so our offsets differ; matching XP
exactly would require handing out pointers OUTSIDE the staging allocation,
which the lock-safety model forbids (`lock_region_ptr` bounds assert).
Deliberate safety tradeoff, kept. (Cube's garbage offsets are pointer diffs
across unrelated per-lock allocations: meaningless, not out-of-bounds.)

### device.c/test_pinned_buffers
Sites: 10070=expected 10075=expected

The test expects a DISCARD re-lock to return the same pinned pointer with
prior contents intact, a driver-specific optimization probe with no cap
branch. Our rename-on-DISCARD model returns fresh backing by design, and
DISCARD contents are spec-undefined, so our behavior is legal. Intent to
keep (the rename model is core).

### device.c/test_lost_device
Sites: 12140=expected 12142=expected 12149=expected 12151=expected
Sites: 12195=expected

Focus-loss/device-lost lifecycle: TestCooperativeLevel/Present/Reset must
report DEVICELOST/DEVICENOTRESET across a fullscreen focus cycle. Our
device is never lost to focus by design (no exclusive fullscreen, no GPU
loss on Metal). The non-OK `TestCooperativeLevel` answers we give are the
DEVICENOTRESET latch a failed `Reset` leaves behind, which is the windowed
API contract test_reset exercises, and the DEVICELOST a frame the layer
failed to encode or submit latches, which no focus change produces.

### device.c/test_check_device_format
Sites: 12685=expected 12690=expected

CheckDepthStencilMatch(..., D3DFMT_D32): native returns NOTAVAILABLE; we
return D3D_OK because D32 genuinely maps to Depth32Float and works. We
advertise MORE than native here, deliberately; not an omitted-cap (`caps`)
case, and our answer is truthful for our backend. 12690 is the R5G6B5
render-target row of that check.


### device.c/test_miptree_layout
Sites: 12780=expected 12819=expected

The test asserts each mip's lock pointer sits at a contiguous offset from
level 0 (single-allocation mip chain). Our staging is one PageBox per mip,
which is load-bearing for the rename-at-overlap versioning model (each
mip's Arc swaps independently); a contiguous chain is structurally
incompatible with that design, which we keep. Site 12819 is the same pointer
layout assertion across six cube faces and their mip levels. Cube staging is
also one PageBox per subresource so a face or mip can rename independently.
Per-subresource pixel data is correct.

The counts are per format: A8R8G8B8, A8 and L8, and ATI2 since the device
offers it, each in the managed, system-memory and scratch pools. A 257-texel
2D chain fails at its eight levels after the first (24 per format, 96 on
every key) and a cube chain at its 53 subresources after the first (159 per
format, 636). The expected pointers of the ATI2 rows step by the pitch the
lock reports, 260 at level 0, which is the byte-per-texel pitch D3D9 gives
the format. ATI1 is not offered and skips.

### device.c/test_cursor_clipping
Sites: 14946=ceiling

The test creates a fullscreen device at the first served mode of at least
640x480 that differs from the desktop mode on both axes, and the cursor clip
must equal the virtual screen, i.e. the desktop mode, before the create
(14930), while the device holds the mode (14946) and after its release
(14955). Under Wine's emulated mode-set win32u clips the foreground
fullscreen window to the physical monitor and reports that rect mapped back
into the mode, so a mode of another aspect than the display's has its
letterbox bars inside the clip: 640x480 on a 3456x2234 panel reads
"(-51,0)-(691,480)". That is win32u's mapping, not ours; the device sets the
mode exactly as native does. The served list is ordered smallest first, as a
driver lists it, so the pick is 640x480 wherever Wine lists it. Under Wine
11.20 14946 fired on a display of another shape (a MacBook panel) and passed
on the CI runner's 4:3 virtual display, hence `ceiling` at 1 on every leg.
Under the arm64 Wine built from Wine 11.21 it reads 0 on a 3456x2234 panel
as well, on every key in every run recorded there; the pin keeps the count
Wine 11.20 read, which `ceiling` tolerates down to 0.

14930 and 14955 pass while the desktop has the display's shape when the
test starts. A desktop of another shape, as a refused restore in
`test_mode_change` earlier in the same process leaves it (see that cluster;
the runner's restart of the session comes after the process), fails both:
win32u maps the clip with no fullscreen window the same way, so the clip
reads the letterboxed rect before the create and again after the release.
That happens only under a Wine without the fix of issue #1183; under Mach9's
Wine the restore passes, so the baseline lists neither site.

### device.c/test_window_position

The test creates a fullscreen device at the monitor's size, shrinks the
window by one pixel on each axis, and after the second such resize expects
the window to keep that rect once events are processed. It passes with a
desktop of the display's shape. A desktop of another shape, as a refused
restore in `test_mode_change` earlier in the same process leaves it (see
that cluster), is scaled onto the display with bars at its sides, and the
window comes back from the event round trip one pixel off, which 15081 then
reads; that the pixel is lost rounding the window's frame through that
scale is conjecture. That happens only under a Wine without the fix of
issue #1183; under Mach9's Wine the restore passes, so the baseline lists
no site of this test.

### device.c/init_d3d9on12_modules
Sites: 15146=ceiling

`win_skip("Direct3DCreate9On12 is not supported…")`: under Wine, win_skip
counts as a test failure. We don't provide the D3D9-on-D3D12 bridge; N/A on
Metal. Ceiling, not expected, because the site only fires where the Wine
build ships a loadable d3d12.dll: the win_skip sits after the three
LoadLibrary calls, and a failed load takes a plain `skip()` that counts
nothing. Mach9's arm64 Wine ships a d3d12.dll that the x86_64 test process
loads (vkd3d-proton, in the dxmt tree its default rules select), so `x86_64`
and `x86_64+scale` read 1. From v0.9.0 on it ships no i386 one, so `i686` and
`i686+scale` read 0 and list no such site; from arm64-11.19-3 up to v0.8.1 it
did, and they read 1. Exporting a stub `Direct3DCreate9On12`
would not clear it: with the export present, `test_d3d9on12` expects `S_OK`
from the device's `QueryInterface` for `IDirect3DDevice9On12` at 15270 and
calls through the returned pointer at 15271, so the test would crash on the
NULL interface.

### device.c/test_d3d9on12
Sites: 15218=expected

`win_skip("Failed to load d3d9on12 modules…")`: the companion to 15146,
same D3D9-on-D3D12 rationale. `expected`, not `ceiling`, because it fires
on both kinds of build: this skip is the module-load failure itself, which
under a Vulkan-less build happens one dll earlier but still lands on this
line's win_skip in `test_d3d9on12`.

### visual.c clusters

### visual.c/z_range_test
Sites: 3919=expected 3921=expected 3923=expected 3926=expected
Sites: 3995=expected 3997=expected

All six depend on a depth clear (0.75) written BEFORE a Present surviving
into later frames with ZWRITE off. Store-action Rule B flips the auto DS
store to DontCare at Present — the deliberate TBDR depth-store elision (the
preserve fix was implemented and reverted to keep the optimization). The
broken() r500 alternatives are ignored by the runner; the primary
assertions need cross-Present depth.

### visual.c/texdepth_test
Sites: 5458=expected 5496=expected 5534=expected 5552=expected

The ps_1_4 depth-gradient math is correct (the same-frame cycle passes and
is absent here). The failing cycles read the gradient across Presents —
the same Rule B depth-store elision as z_range_test.

### visual.c/pixelshader_blending_test

Renders into a one- or two-channel texture (G16R16, R16F, G16R16F, R32F,
G32R32F) with blending on, then samples it and expects absent channels to
read as 1.0. L8 is the other case: the test expects green and blue to repeat
the luminance (visual.c:11970, 0x00181818 blended), which the RRR1 swizzle of
its R8 sampling view gives. Render targets now keep separate attachment and
sampling views, including both linear and sRGB roles for X8 formats. Apple
GPUs apply the sampling swizzle while stored channels retain their blended
values, so the test passes.

### visual.c/test_fetch4
Sites: 15786=ceiling

Fetch4 uses native gather for point-filtered 2D L8/L16/R16F/R32F/A8 and
INTZ/DF16/DF24 samplers. GET4 and GET1 commands through D3DSAMP_MIPMAPLODBIAS
set and clear a latch; numeric bias writes preserve it. Gather honors projected
coordinates and reads the base mip, including texldb/texldd/texldl. DF16/DF24
raw reads now return (depth, 0, 0, 1), while INTZ broadcasts depth.

The basic gather and DF raw-depth checks pass on every leg.

15786 keeps its existing ceilings. The test writes only four bytes of each
format texture, so projected L16/R16F samples can read unwritten texels. ATI1
is outside the supported Fetch4 format set and keeps ordinary sampling, with
alpha one rather than a fourth gathered texel. A8R8G8B8 also keeps ordinary
sampling; its unwritten texels can have alpha one rather than the expected zero.
These cases account for the remaining format-site failures. Keep the higher pins
because counts vary with allocation contents.

### visual.c/fp_special_test
Sites: 16581=expected

VS special-float ops on NaN/±inf: the test accepts four distinct vendor
results (r500/r600/nv40/nv50) plus broken(warp) — special-value handling is
GPU-defined, not spec-mandated. The one failure left is the `def1` case, a
`def` constant holding a NaN moved into the output: our Metal GPU produces a
fifth valid IEEE result matching no vendor's encoding (0x008000ff).
Matching a specific vendor is neither feasible nor desirable. No capability
involved (old `caps` tag incoherent). `nrm` of a zero vector returns its
source, the zero vector the test's hardware gives, so it passes.

### visual.c/test_multisample_mismatch
Sites: 21028=expected 21031=expected 21107=expected 21110=expected

The whole test draws with a multisampled render target beside a
single-sampled depth buffer and the other way round. Metal rejects a render
pass whose attachments disagree on sample count, so mtld3d drops the
mismatched depth attachment; the draws land but the depth test does not
gate them. The pipelines and clear quads built for such a pass declare no
depth or stencil format either, since Metal rejects a pipeline that names a
format the pass has no attachment for. D3D9 never defined the case: every
assertion here carries a second accepted colour under `broken()`, and the
comments in the test record that AMD and Nvidia disagree about whether the
draw happens at all.

### visual.c/test_max_index16
Sites: 24281=expected 24283=expected

Metal treats index 0xffff as the un-disableable uint16 primitive-restart
sentinel, dropping the triangle that uses it; the test additionally writes
vertex 0xffff OUTSIDE its lock (UB, may never reach the GPU). broken(warp)
shows even the MS reference rasterizer fails this; the runner ignores
broken(). Accepted platform limitation (no cap branch — old `caps` tag was
wrong).

### visual.c/test_mvp_software_vertex_shaders
Sites: 24754=expected

The test creates a mixed device, leaves it in hardware mode
(`SetSoftwareVertexProcessing(FALSE)`) and draws with a `vs_2_0` that
`def`s and reads `c256`. On Windows the first draw fails and the second
draws the vertex colour (red); 24754 checks that second draw. The layer
draws with the shader in either mode, so the quad comes out the `def`
colour (`0x00ffffff`), as it does in software mode. That is the kept
divergence "A mixed device draws its software-sized shaders in hardware
mode" above. The `todo_wine` checks around it pass inside their todo
blocks (24717 creation, 24774 the software-mode colour, 24791 the `c256`
write) or fail inside them (24730 the first draw's `INVALIDCALL`, 24737
its blank result, and 24825, whose relative read of `c[256]` comes from a
shader that `def`s `c1` and names no register past `c255`, so its overlay
still clamps at `c255`), and the runner counts none of them.

### visual.c/test_map_synchronisation
Sites: 25296=flaky

The failing config is exactly the plain (no DISCARD/NOOVERWRITE) PARTIAL
lock of a contended Direct vertex buffer, which native stalls for. Our buffer-
rename design deliberately removed that stall (`plan_lock` →
`ContendedPartial`, which `vb_lock` writes in place); re-adding it is the
only fix and is a rejected perf regression. An index buffer settles the same
lock against the bytes its unretired draws read (`refine_index_lock`), which
needs no stall unless another lock is open, but a vertex buffer has no such
bound (see the kept divergence above). Whether the
test observes the divergence is a per-run CPU-vs-GPU race (the probe's Lock
write lands before or after the GPU consumes the in-flight draw), so the
count flutters between 0 and 1 across runs of the same binary; it read 0 on
the CI runner and tripped the stale-baseline gate (PR #12), hence the flaky
tolerance. That race is in the observation only, not in the decision:
`plan_lock` is a pure function of a `coherent_seq` its caller read once
with Acquire before calling, and only the unix side raises that counter
(`fetch_max`, on GPU retirement), so a stale read can turn a legal
in-place write into a needless rename but never the reverse. The kept
divergence itself is unchanged.

### visual.c/test_mipmap_upload
Sites: 27834=expected

The app writes the whole mip chain through a single level-0 lock pointer;
with per-mip PageBox staging the upper mips never receive the data. Same
architecture-we-keep rationale as test_miptree_layout — but this is the
weakest `expected` in the file: it produces wrong rendered pixels for a
real-app pattern (Wine cites shipped titles). If the per-mip staging
commitment is ever softened, retag `real` first.

### visual.c/test_default_attribute_components
Sites: 28186=expected

FLOAT→unorm rounding at exactly .5: Metal rounds 76.5 up (77), refrast
truncates (76). A ±1 GPU rounding-convention difference with no cap branch;
mimicking refrast exactly is not feasible or desirable.

### visual.c/test_map_partial_range
Sites: 29610=expected

Each case fills a vertex buffer with a red quad, draws it once so the
buffer reaches the GPU, then locks four bytes at offset 0 or 20 and writes
a green quad over the whole buffer through that pointer. Native uploads the
whole buffer on unlock, except from `D3DPOOL_MANAGED`, which uploads the
locked range and keeps drawing red. A buffer other than a `D3DPOOL_DEFAULT`
`D3DUSAGE_DYNAMIC` one uploads only the range its `Lock` named, the kept
divergence of that name under "Kept divergences". So the seven cases of a
static `D3DPOOL_DEFAULT` buffer (cases 0 to 2) or of a `D3DPOOL_SYSTEMMEM`
one (cases 9 to 12) read the red quad (`0x00ff0000`), 7 on every key; the
`DEFAULT` `DYNAMIC` cases (3 to 6) and the `MANAGED` ones (7 and 8) pass.

### visual.c/get_rt_readback
Sites: 199=expected

`point_match` walks outward from a point's centre until the colour changes
and compares that radius with the size the test set; under the scaled leg
every point's edge reads the resolve's blend one pixel wider than the
rasterized point, so the radius it finds is off by one at every size ("The
scaled leg").

### visual.c/texkill_test
Sites: 5643=expected 5652=expected 5668=expected 5670=expected 5704=expected
Sites: 5713=expected 5731=expected

Every probe sits one pixel inside a `texkill` boundary (x = 66, 575 or 578
on row 49) and reads the blend of the killed and the surviving side
(`0x9f6000`, `0xdf2000`) rather than the pure colour ("The scaled leg").

### visual.c/test_fragment_coords
Sites: 10867=expected 10869=expected 10871=expected 10873=expected

The four probes straddle the reported centre (319/320, 239/240), where the
four `vPos` quadrant colours meet, and each reads the blend of its two
neighbours (`0x00dfdf` for `0x00ffff`). The register itself answers in the
reported space since #403: before it every probe read the wrong quadrant
outright. The fraction assertion passes, `frc(vPos)` stays zero under the
scale ("The scaled leg").

### visual.c/test_pointsize
Sites: 11600=expected 11602=expected 11604=expected 11606=expected
Sites: 11654=expected 11665=expected 11669=expected 11672=expected
Sites: 11677=expected 11680=expected 11683=expected 11686=expected

Point sizes are stated in reported pixels and kept there (the vertex
epilogue converts them to render pixels, see `points.rs` in the end-to-end
suite), but the test probes each point's edge to the pixel and a one-pixel
point outright; every such probe reads the resolve's blend (`0xe3`, `0xfb`,
`0xdf` channels) ("The scaled leg").

### visual.c/test_viewport
Sites: 14182=expected 14199=expected

Pixel (1, 119) and (1, 360) lie on the first column and the first and last
rows of a viewport bound, and read a one-eighth blend (`0x202020`) of the
colour across it ("The scaled leg").

### visual.c/clip_planes
Sites: 16277=expected 16279=expected

The plane cuts the quad at y = 240.5 in the reported space and the probes
sit on rows 240 and 241, the two rows either side of it; under the scale
that edge falls inside one render row and both probes read its blend
(`0x9ca13c`) ("The scaled leg").

### visual.c/test_filling_convention
Sites: 27557=expected

The test draws into 2x2 to 8x8 render targets and copies each onto the back
buffer with `StretchRect` before probing it pixel by pixel; a target that
small resampled onto the scaled back buffer has no pixel that is not a
boundary, so every probe reads a blend (`0x24db` for `0x00ff`). 221 hits,
one per pixel per case ("The scaled leg").

### visual.c/test_ffp_w
Sites: 28397=expected 28421=expected

Both probes sit on the edge of the w-tested quad and read the one-eighth
blend (`0xdf0020` for `0xff0000`) in both the declaration and the FVF form
("The scaled leg").

### stateblock.c clusters

### d3d9ex.c clusters

`Direct3DCreate9Ex` hands out an extended interface, so every test of the
subtest creates its extended device and runs to the end with no crash on
every key. Three causes carry most of the sites, each a kept
divergence (see "Kept divergences"). Every window `create_window` makes is
`WS_MAXIMIZE`, and a maximized window's back buffer follows its client rect
(the rule `device.c/test_scissor_size` explains), so a test that asked for a
smaller back buffer reads the window's size, and a pixel probe at a fixed
coordinate reads another part of the frame; 26 sites come from it. The
user-memory copy and the absence of occlusion status are the other two. The
window and focus sites are the same decisions the `device.c` clusters record.
Leaving fullscreen follows the device's kind as the reference does: an
extended device leaves the window at the fullscreen rect and gives it back
the style it had, visibility included, so `test_window_style` passes.

### d3d9ex.c/test_user_memory
Sites: 775=expected 806=expected 819=expected 842=expected 843=expected
Sites: 872=expected

775, 806, 819 and 843 expect `LockRect` to hand back the application's own
pointer, and 842 the packed pitch (33 for an L8 row 33 texels wide; ours is
36): the user memory is copied into the level, which keeps the layer's
staging. 872 reads the drawn ramp at (320, 240) of the maximized window's
back buffer, which is a tenth of the way across rather than the middle, and
reads 0x171717 where the middle reads 0x7f7f7f; the end-to-end suite reads
the middle of the same draw on a 640x480 back buffer.

### d3d9ex.c/test_reset
Sites: 1098=expected 1105=expected 1106=expected 1114=expected 1115=expected
Sites: 1145=expected 1152=expected 1153=expected 1162=expected 1163=expected

The scissor rect, the viewport and the swap chain's back buffer after a
windowed `Reset` to 400x300 and to 500x400 read the maximized window's client
rect. The state the extended `Reset` keeps (render states, the viewport's
depth range, the bindings) and the fullscreen sizes pass.

### d3d9ex.c/test_reset_ex
Sites: 1677=expected 1684=expected 1685=expected 1693=expected 1694=expected
Sites: 1726=expected 1733=expected 1734=expected 1743=expected 1744=expected

The `ResetEx` counterparts of the `test_reset` sites: the windowed requests
read the maximized window's client rect. The mode checks pass.

### d3d9ex.c/test_user_memory_getdc
Sites: 1990=expected 1996=expected 1997=expected

1990 expects the DIB a `GetDC` maps to be the application's user memory, and
1996/1997 expect what GDI draws through it to land there: the user memory is
copied once, so neither side reaches the other.

### d3d9ex.c/test_lost_device
Sites: 2039=expected 2046=expected 2049=expected 2051=expected 2153=expected

Each expects `S_PRESENT_OCCLUDED` from `CheckDeviceState` or a present while
another window is in front, where the device answers `D3D_OK`: no exclusive
mode is taken and an occluded present costs nothing, so no occlusion status
is reported. 2039, 2046 and 2153 accept `D3D_OK` as a `broken()` answer, and
`D3D_OK` is what the device gives, but `broken()` only holds on Windows, so a
run under Wine counts it; 2049 and 2051 accept no `D3D_OK` at all. The
`TestCooperativeLevel` and `Reset` assertions pass.

### d3d9ex.c/test_wndproc
Sites: 2920=expected 2924=expected
Sites: 2949=expected 2957=expected 3007=expected 3036=expected 3107=expected
Sites: 3183=expected 3203=expected 3209=expected 3230=expected

The extended copy of `device.c/test_wndproc`, and the same decisions. The
fullscreen create activates the focus window, so its messages (2908) and
the focus and foreground windows after it (2913, 2915) pass, as `device.c`
4203/4208/4210 do. Not driven: activation or mode message generation on
focus loss, re-activation or mode change (2949, 3007, 3036, 3183, 3203),
the cursor subclass on the device
window rather than a subclass of the focus window (2920, 2924, 3230), no
focus-window minimize (3107), and a `WINDOWPOS` the message walk never
reaches (3209, as `device.c` 4547). 2957 expects `S_PRESENT_OCCLUDED` from
`CheckDeviceState` after the focus loss, the occlusion decision above.

d3d9ex runs on the display's own mode even after a refused restore in
`device.c/test_mode_change`, because the runner starts the prefix's session
again after it (see that cluster). On a desktop as small as 800x600 the
served list holds no pair of other sizes the test's pick accepts and the
test skips its mode tests at 2838 ("Could not find adequate modes"). Every
key reads:

| Count | Sites |
| --- | --- |
| 2 | 2920, 2924, 2949, 2957, 3007, 3036, 3230 |
| 1 | 3107, 3183, 3203, 3209 |

### d3d9ex.c/test_wndproc_windowed
Sites: 3331=expected 3345=expected 3349=expected 3356=expected 3399=expected
Sites: 3421=expected 3425=expected 3432=expected

As `device.c/test_wndproc_windowed`: 3349 and 3425 expect the focus window
subclassed in fullscreen, and the other six the device window's procedure
unchanged, which the cursor subclass changes on purpose.

### d3d9ex.c/test_backbuffer_resize
Sites: 4031=expected 4032=expected

The back buffer held across `Reset` keeps its old size, as it should; the
size it had was the maximized window's rather than the 640x480 requested.
The detach itself passes: the held surface's container is the device and a
new back buffer object is handed out.

### ATI2 in test_resource_access, test_surface_blocks and test_lockrect_offset

ATI2 is offered as a 2D and cube texture, backed by BC5, so the ATI2 rows of
`test_resource_access` in `device.c` and `d3d9ex.c`, the ATI2 row of
`test_surface_blocks`, `test_lockrect_offset` and `test_miptree_layout`,
and the 2D and cube ATI2 passes of `visual.c/test_updatetexture` run instead
of skipping. The `d3d9ex.c` volume loop creates an ATI2 volume in the
scratch pool without asking `CheckDeviceFormat` first, and the scratch
create now succeeds, so 4691 passes. Every other run row passes, the lock of
a non-dynamic default-pool level and cube face (device.c:13952,
d3d9ex.c:4639) and the scratch plain's pitch of 128 and offset of 7740 at
(60, 60) (device.c:8503, 8515) included; the only new failures are the
`test_miptree_layout` pointer counts. Volumes and offscreen plains outside
the scratch pool stay refused and unadvertised, so the volume rows of
`device.c/test_resource_access` and `test_updatetexture` still skip, and
the plain rows' `todo_wine` checks of the refusal print `Test succeeded
inside todo block`, which the runner does not count. `test_3dc_formats`
asks for ATI1 as well and still skips.

D3D8's image surface is the exception: D3D8 makes it in system memory under
the scratch pool's creation rule, ATI2 included. `d3d8.dll` creates it
through the D3D9 device's `IMtld3dPrivate` interface, which makes the
system-memory plain a D3D9 application cannot, so
`d3d8/device.c/test_surface_blocks` (6575) and
`d3d8/device.c/test_resource_access` (10066) pass.

### d3d9ex.c/test_sysmem_draw
Sites: 4885=expected 4910=expected 4948=expected

Each draws a gradient over the whole back buffer and probes (320, 240),
expecting its middle; on the maximized window's back buffer that point sits
near the green corner (0x04e318). The draws from system-memory buffers
themselves are correct.

### d3d9ex.c/test_pinned_buffers
Sites: 5062=expected 5067=expected

As `device.c/test_pinned_buffers`: a `D3DLOCK_DISCARD` re-lock renames the
buffer rather than handing back the pinned pointer with its contents.

### d3d8_test.exe clusters

`d3d8.dll` hands each call to mtld3d's `d3d9.dll`, so most d3d8 sites are a
D3D9 cluster's decision seen through the D3D8 API, and their prose points
there. The sites keep d3d8's own line numbers under the `d3d8/` prefix, and
only the `i686` keys carry them. The D3D8 differences the frontend
makes itself pass: caps cut to D3D8's flags, the default `D3DRS_POINTSIZE_MIN`
of 0, the depth surface checked against the target, the viewport checked
against the target, `CopyRects` by pool, the refused vertex shader whose
program reads an input its declaration does not supply
(`d3d8/device.c/test_shader`, `d3d8/visual.c/test_vshader_input`), the
lock-rectangle checks of a
non-texture surface, and the refused lock of a back buffer that is not
lockable. The pinned release's Wine builds no `d3d8_main` subtest, only these
three.

### d3d8/device.c/test_cursor_pos
Sites: 1330=ceiling

The test warps the cursor with `SetCursorPos` and the device's
`SetCursorPosition` and counts the `WM_MOUSEMOVE` its window receives at
each expected point. It misses one on the CI runners' virtual display and on
one development Mac, and receives all eight on another, while the `d3d9`
copy of the test passes on all of them. Wine's own `d3d8.dll` over wined3d
misses the same message on the same Mac and Wine. Which message is missing
turns on how the display delivers the moves of a warped cursor, not on the
device: the device only forwards the position to D3D9's
`SetCursorPosition`. The pin is CI's count; a display that delivers all
eight reads zero, below it.

### d3d8/device.c/test_reset
Sites: 2065=expected 2067=expected 2076=expected 2078=expected

2065/2067 and 2076/2078 are the fullscreen Resets to 32x32 and 801x600,
which the `d3d8` test makes with the display's format (the `d3d9` copy
zeroes it, see `device.c/test_reset`), so they succeed: the size is not
checked against the mode list, and no `DEVICENOTRESET` follows.

### d3d8/device.c/test_wndproc
Sites: 3175=expected 3179=expected 3203=expected 3213=expected 3217=expected
Sites: 3242=expected 3247=expected 3251=expected 3268=expected 3293=expected
Sites: 3365=expected 3368=expected 3373=expected 3416=expected 3450=expected
Sites: 3470=expected 3474=expected 3485=expected

The `d3d8` copy of `device.c/test_wndproc`, and the same decisions: the
cursor subclass on the device window rather than a subclass of the focus
window, no activation or mode messages on focus loss, re-activation or mode
change, no focus-window minimize, and a device never lost to focus.
3373 is the first iteration of 4428 there: a window that was never minimized
has no position to restore.

### d3d8/device.c/test_wndproc_windowed
Sites: 3592=expected 3606=expected 3610=expected 3617=expected 3660=expected
Sites: 3682=expected 3686=expected 3693=expected

As `device.c/test_wndproc_windowed`: two expect the focus window subclassed
in fullscreen, the other six the device window's procedure unchanged, which
the cursor subclass changes on purpose.

### d3d8/device.c/test_window_style
Sites: 4086=expected

As `device.c/test_window_style` 5216: the fullscreen extended style without
`WS_EX_TOPMOST`, whose z-order change deadlocks Wine's mac driver.

### d3d8/device.c/test_mode_change
Sites: 4381=expected

The focus window, which the device never touches, reads (0,5)-(400,305)
for the (0,0)-(400,300) it was created at, after the test's own
`ChangeDisplaySettingsW` while a fullscreen device is on another window
(another display reads (0,7)-(400,307)). Wine's own `d3d8.dll` over wined3d
fails the same assertion with the same rect on the same Wine and display, so
the move is the mode switch's, not the device's. The `d3d8` copy creates both
windows `WS_OVERLAPPEDWINDOW | WS_VISIBLE` at (0,0) (its comment: so the
release restores the mode on a testbot); the `d3d9` copy creates them hidden
and passes. That Wine's mac driver moves a visible titled window at the top
of the screen down by the menu bar's share of the emulated mode is
conjecture. Desktop mode switching is out of scope (`device.c/test_mode_change`).

### d3d8/device.c/test_device_window_reset
Sites: 4811=expected 4814=expected

As `device.c/test_device_window_reset`: the cursor subclass follows the
device window across the retarget.

### d3d8/device.c/test_lockrect_invalid
Sites: 5844=expected

A 2D texture's level takes an invalid rectangle in D3D8 as in D3D9, and the
lock clamps it, so the offset differs from the test's arithmetic on the
unclamped rectangle, as `device.c/test_lockrect_invalid` records. 30 hits:
ten invalid rectangles in each of the three texture pools. The image
surface and the cube faces refuse the rectangle as D3D8 does.

### d3d8/device.c/test_pinned_buffers
Sites: 6852=expected 6857=expected

As `device.c/test_pinned_buffers`: a `D3DLOCK_DISCARD` re-lock renames the
buffer.

### d3d8/device.c/test_lost_device
Sites: 8578=expected 8580=expected 8587=expected 8589=expected 8632=expected

As `device.c/test_lost_device`: the device is never lost to focus.

### d3d8/device.c/test_check_device_format
Sites: 9008=expected 9013=expected

As `device.c/test_check_device_format` 12685/12690: D32 matches, because
it is backed by `Depth32Float` and works.

### d3d8/device.c/test_miptree_layout
Sites: 9103=expected 9142=expected

As `device.c/test_miptree_layout`, with the same counts: 96 for the 2D
chains and 636 for the cube chains.

### d3d8/visual.c/z_range_test
Sites: 2434=expected 2436=expected 2438=expected 2441=expected
Sites: 2512=expected 2514=expected

As `visual.c/z_range_test`: the depth cleared before a `Present` is not
stored past it.

### d3d8/visual.c/test_max_index16
Sites: 10320=expected 10322=expected

As `visual.c/test_max_index16`: Metal restarts the strip at index 0xffff.

### d3d8/visual.c/test_map_synchronisation
Sites: 10734=flaky

As `visual.c/test_map_synchronisation`: the plain partial lock of a busy
vertex buffer writes in place without a stall, and whether the test sees it
is a race.

### d3d8/visual.c/test_mipmap_upload
Sites: 12242=expected

As `visual.c/test_mipmap_upload`: the chain written through the level-0
pointer, which per-mip staging does not carry to the upper levels.

### d3d8/visual.c/test_map_partial_range
Sites: 12778=expected

As `visual.c/test_map_partial_range`, with the same seven cases: a static
`D3DPOOL_DEFAULT` or a `D3DPOOL_SYSTEMMEM` vertex buffer uploads only the
four bytes its `Lock` named, so the green quad written through the pointer
does not reach the draw, which reads red (`0x00ff0000`).

### Wide-format offscreen conversion

Same-size DEFAULT offscreen `StretchRect` converts A16B16G16R16 and
A32B32G32R32F directly into A8R8G8B8. UNORM16 channels round to the nearest
8-bit normalized value; float channels clamp to [0, 1] and round only at the
final destination, with NaN mapping to zero. Partial rectangles preserve the
pixels outside them through the existing staging ownership path. Contended
conversion staging is renamed so queued uploads and retries retain their
source bytes. A destination upload following an ordered GPU copy uses the
ordered blit stream instead of running ahead of that copy at the frame head.
Ordinary GPU copies and draws keep their existing routes.

The format gate rejects other cross-Metal-format offscreen pairs without a
CPU codec before scheduling uploads. This is an implementation limitation,
not a native format restriction; render-target destinations retain their GPU
conversion path. Wide-to-wide, other wide destinations and offscreen scaling
remain unsupported. Adding these two codecs does not broaden the separately
validated UpdateSurface/UpdateTexture format set. The existing device.c
StretchRect matrix covers A8R8G8B8, X8R8G8B8 and R5G6B5, so these corrections
are pinned by end-to-end pixel regressions rather than a baseline reduction.

### visual.c/yuv_layout_test, YV12 and NV12

The test creates a 20x16 DEFAULT offscreen plain per format, behind two
gates: `CheckDeviceFormat(SURFACE, usage 0)` (`visual.c:13109`) and
`CheckDeviceFormatConversion` into the back-buffer format (`visual.c:13115`).
Both now answer yes for YV12 and NV12, so the planar halves run instead of
skipping.

The layout the test writes is relative to the lock pitch, never to the width:
the chroma starts at `Pitch * height`, YV12 stores a V plane and then a U
plane whose rows stride `Pitch / 2`, NV12 one interleaved plane whose rows
stride `Pitch`. mtld3d reports the width rounded up to four bytes as the
pitch, allocates `Pitch * (height + ceil(height / 2))` bytes, uploads them
verbatim into one R8 texture as wide as the pitch, and addresses every plane
from the pitch in the fragment decode and in the CPU converter. wined3d
stores the same single-channel image but places the YV12 half-planes at half
the texture width, which agrees only when the pitch equals the width; DXVK
reports the same pitch and then addresses by the extent. Neither difference
is visible at the test's 20x16.

The probes expect reduced-range BT.601 within 1 (`visual.c:13192`,
`visual.c:13195`), the matrix the packed formats already decode with. DXVK
converts with BT.709 and answers the conversion query no for both formats, so
it takes the 13115 skip and its colours are never checked here.

Limits: DEFAULT pool only, YV12 heights even (the origin of the U plane of an
odd-height surface follows `floor(height / 2)` rows in the test's arithmetic
and `ceil(height / 2)` in a writer that stores the rounded-up row count, and
the test's even surface pins neither), no texture advertisement (wined3d's
choice; DXVK advertises one), and unfiltered chroma. The test's `ColorFill`
calls expect `S_OK` only and read nothing back; mtld3d returns it and leaves
the surface unfilled, as for YUY2 and UYVY.

### visual.c/tssargtemp_test

The fixed-function cascade supports the optional TSSARGTEMP capability.
RESULTARG selects CURRENT or a fragment-local TEMP register initialized to
zero. Both color and alpha read the pre-stage register values before the
whole result is assigned. The final output remains CURRENT. The Wine test
at 12222 combines independently retained red CURRENT and green TEMP values
into yellow; the focused end-to-end tests additionally cover initialization,
modifiers, destination changes, stateblocks, and Reset. No uniform or texture
allocation backs the register.

### visual.c/test_per_stage_constant and test_texture_blending

PERSTAGECONSTANT is advertised. D3DTA_CONSTANT selects the current stage's
D3DTSS_CONSTANT color, with alpha-replicate and complement modifiers. Values
use fragment constants rather than shader keys. Only a shader consuming a
stage constant extends the existing texture-factor buffer, to at most nine
float4 rows. Ordinary shaders keep their existing one-row construction and
unused-buffer bind suppression.

The dedicated test expects 0xa1b2c3, complement 0x5e4d3c, alpha-replicated
0x808080 and alpha-blended 0x80007f at 19686/19704/19722/19744. Together with
TSSARGTEMP, the capability also opens test_texture_blending after its two
capability guards. Its individual cases still check TextureOpCaps; the
twelve BUMPENVMAP rows run since the bump-environment operations are
advertised (see "Fixed-function bump-environment mapping"). Raw
D3DTSS_CONSTANT defaults remain zero, as device.c:7742 asserts. ALL and
recorded stateblocks retain the value; this feature preserves the existing
PIXEL preset exclusion rather than changing capture policy.

### visual.c/volume_v16u16_test and test_signed_formats

V16U16 textures use native RG16Snorm storage, with missing blue and alpha
set to one. The signed-format and volume tests run through the same native
byte uploads as other mapped formats. 2D and cube AUTOGEN requests answer
D3DOK_NOAUTOGEN and create one actual level with the public usage retained;
no mip-generation work is submitted. Render-target and sRGB queries remain
unavailable.

Q8W8V8U8 textures use native RGBA8Snorm storage with four signed channels.
The negative Q channel follows signed normalization, including a floor of
minus one for both minimum encodings. The legacy R200 exception in Wine's
signed-format alpha test is not an emulated target. All four lanes are
stored, so sampling needs no conversion and no view swizzle. Render-target
and sRGB capabilities stay absent; AUTOGEN texture/cube requests preserve
usage but use one actual level with no generated chain. DYNAMIC creation in
the MANAGED and the SCRATCH pool is rejected for every format and every
texture type, the way D3D9 rejects it, rather than for the signed and packed
ten-bit formats alone or for volumes alone. X8L8V8U8 and L6V5U5 remain
separate capabilities. V8U8, V16U16 and Q8W8V8U8 2D textures answer
`D3DUSAGE_QUERY_LEGACYBUMPMAP`, the source formats of the fixed-function
bump-environment stages.

Q16W16V16U16 textures use native RGBA16Snorm storage and the same scoped
NOAUTOGEN and unavailable render/sRGB policies. All four lanes are stored
and no view swizzle applies. Upstream Wine has no Q16 positive row in
test_signed_formats; existing mode/conversion references do not establish
signed pixel correctness. Dedicated end-to-end tests pin
all four signed16 lanes, alpha, eight-byte transport and float32 sampling
precision. This feature does not claim a Wine positive-pixel skip reduction.

ColorFill of a DEFAULT offscreen plain surface in V8U8, V16U16, Q8W8V8U8 or
Q16W16V16U16 writes each D3DCOLOR channel as the nearest nonnegative signed
code, R, G, B, A into U, V, W, Q, which is the value a clear of the matching
signed-normalized attachment to the colour's [0, 1] floats stores. The format
table of visual.c/color_fill_test has no signed row and no other upstream test
fills a signed surface, so no site moves. Dedicated end-to-end tests pin the
whole and sub-rect bytes, the texels around a sub-rect, the rejected CPU-pool
and texture-level destinations, and the upload the GPU samples.

### device.c/test_getdc, A2R10G10B10

A2R10G10B10 textures and CPU surfaces are creatable, stored as native
BGR10A2Unorm. D3D9 packs blue in the low ten bits, then green, red and the
two alpha bits, which is that Metal format's layout, so locks expose the
native words and sampling needs no conversion and no view swizzle.

The A2R10G10B10 row of test_getdc used to skip because neither the SYSTEMMEM
surface nor the MANAGED texture could be created. It now runs and passes:
the row expects GetDC to fail and the out pointer to stay untouched, and the
format has no GDI mapping. The row uploads no pixels. The other upstream
references are the display-format table of test_display_formats, where the
format is a render target but stays no display or back-buffer format, and the
identity row of test_format_conversion. test_display_formats expects windowed
CheckDeviceType to accept a back buffer that renders and converts to the
display format. Native drivers do not offer A2R10G10B10 there, so
CheckDeviceType refuses it windowed and CheckDeviceFormatConversion refuses it
towards X8R8G8B8 and R5G6B5, the display formats the device has (see "Kept
divergences"). A2B10G10R10 is no back-buffer format and the test does not walk
it, so its conversions stay accepted.

The format renders: BGR10A2Unorm is a colour attachment that blends,
multisamples and resolves on every Apple GPU family, and its layout is the
D3D9 one, so a written colour lands in the right lanes with no swizzle. sRGB
writes stay linear for want of an sRGB twin, and sRGB and legacy bump-map
queries are rejected. Texture and cube AUTOGEN answers NOAUTOGEN with one
physical level and the requested usage retained, although the format renders:
that is the create policy, not a limit of the format. The end-to-end suite
checks ten-bit precision per lane, the four alpha codes and the raw lock and
copy words, sampled and rendered. ColorFill of a DEFAULT offscreen plain
surface encodes each channel to its nearest code; the rounding of a Windows
driver has not been measured.

### A2B10G10R10 textures and render targets

A2B10G10R10 textures and CPU surfaces are creatable, stored as native
RGB10A2Unorm. D3D9 packs red in the low ten bits, then green, blue and the
two alpha bits, which is that Metal format's layout and the mirror of
A2R10G10B10, so locks expose the native words and sampling needs no
conversion and no view swizzle.

Upstream names the format twice. test_display_modes (device.c:2616) expects
EnumAdapterModes to answer INVALIDCALL, and it still does: the format
renders but stays no display or back-buffer format. test_format_conversion
(visual.c:28241) lists it in `all_formats`, where the identity pair already
answered S_OK and every other pair accepts either answer. Neither row creates
a resource, so there is no skip to open and no failing site moves on any leg.

The format shares the A2R10G10B10 policy: it renders, sRGB writes stay
linear, sRGB and legacy bump-map queries are rejected, texture and cube
AUTOGEN answers NOAUTOGEN with one physical level, and ColorFill of a DEFAULT
offscreen plain surface encodes each channel to its nearest code. The
end-to-end suite runs the A2R10G10B10 scenarios in this lane order and adds
two witnesses of the order itself: the same word written to both formats
samples with red and blue exchanged, and copies between the two formats are
rejected with the destination unchanged.

### visual.c/volume_dxtn_test and device.c/test_volume_blocks

DXT1 to DXT5 volume textures are creatable in every pool, stored as native
BC1, BC2 and BC3 textures: a 3D texture when the base depth is above one, the
2D texture every depth-one volume already uses otherwise. Locks expose the
compressed blocks with a row pitch of one block row and a slice pitch of the
level's block rows, and uploads copy them verbatim, so nothing is decompressed
and no shader or draw-time work is added. The level's compressed-layout
marker (a zero bytes-per-pixel) is kept through volume creation, so an upload
of a level that has reached one slice counts block rows, not texel rows, and
the alignment repack never asks for bytes past the level's staging. That path
was reachable before this capability through a SCRATCH volume bound for
sampling. Cube creation keeps the marker as well, and the repack checks the
rows it is asked for against the staging length before it copies.

volume_dxtn_test (visual.c:18736) skipped its DXT1, DXT3 and DXT5 rows on the
VOLUMETEXTURE query and now runs them: three skips fewer and the row's eight
readbacks at visual.c:18779 per format on every visual leg, all expected to
pass, including the scaled legs (the back buffer is read at reported
coordinates). test_volume_blocks (device.c:10709) takes its supported branch
for the five DXT rows, where DEFAULT, SYSTEMMEM and MANAGED creates of every
block-aligned size now succeed as device.c:10756 expects; its pitch, offset
and misaligned-box checks already ran against the SCRATCH volume. A
successful create skips the null-pointer check of a failed one, so the device
assertion total can fall while nothing fails. No failing site is expected to
move on any leg, and the table has no DXT2 or DXT4 row in visual.c.

Volume queries accept DYNAMIC, FILTER, SRGBREAD, VERTEXTEXTURE and WRAPANDMIP
for the five formats and reject SRGBWRITE, RENDERTARGET, DEPTHSTENCIL,
POSTPIXELSHADER_BLENDING and AUTOGENMIPMAP. SRGBREAD covers DXT2 and DXT4 on
volumes, as on 2D and cube textures, because BC2 and BC3 have sRGB views, and
no upstream test asks it of either format. ATI1, ATI2 and packed-YUV volumes
stay unadvertised and SCRATCH-only. DXT2 and DXT4 keep their format identities and
share the DXT3 and DXT5 block encodings: the stored blocks are sampled as they
are, with no multiply or divide by alpha, and the application chooses its
blend factors.

### device.c/test_surface_format_null and visual.c/test_null_format

`NULL` is offered as a 2D render target, and a `NULL` render target 0 binds
no colour texture, shaped after the bound depth surface, so its draws and
region depth clears take the depth-only pass at the depth surface's extent,
scale and sample count. A lockable `NULL` surface locks to a CPU copy, and a
colour `Clear` through one changes nothing.

test_surface_format_null (device.c:9372) skipped at its first query
(device.c:9393) and now runs to its end: the texture and depth-match answers,
the lockable 128x128 surface and its lock, the colour clear with no depth
surface, and the full-chain texture create, every `ok()` passing.
test_null_format (visual.c:24839) skipped at visual.c:24922 and now runs
both readbacks, and every assertion passes on all four keys. On the
`+scale` keys its draw through the unscaled 400x300 colour target over the
scaled implicit depth surface draws into an unscaled copy of that surface,
which is carried back before the back buffer reads it (`docs/STATUS.md`, a
colour target and a depth surface on different grids).
Neither test logs a Metal validation line on any of the four keys.
