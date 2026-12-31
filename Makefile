# One Wine install, named by WINE_SDK from the environment or the command line:
# the directory holding `bin/wine` and `lib/wine`. It is both the Wine every
# Wine leg runs under and the SDK the PE builds take `bin/winebuild` and Wine's
# link archives from. `make install` installs into it (and into
# WINE_INSTALL_DIR, below), `make test`, `make conformance` and the benchmarks
# run under it, and `windows/shim/build.rs` reads it. Unset or empty, it is the
# arm64 Wine of the Mach9 release WINE_RELEASE pins, fetched once per tag
# (WINE_RELEASE_TREE, below); a WINE_SDK the caller gives always wins. The
# goals that read nothing in it run without it, and fetch nothing, when the
# make names only them (WINE_FREE_GOALS, below). It is a wine-build arm64 Wine:
# it runs x86 programs through FEX, keeps mtld3d in `lib/wine/d3d9/mtld3d` and
# loads it from there through its compatdb.so, and carries the link archives of
# every PE architecture the builds link: i386 for the i686 build, and aarch64,
# whose archives hold an ARM64 and an ARM64EC half, for the ARM64X build. An
# x64 game loads the ARM64X build there. An x86_64 Wine, which holds
# `lib/wine/x86_64-unix` instead, cannot run the ARM64X build and is refused
# (WINE_ARM64_CHECK, below).
#
# WINE_SDK_REQUIRE below lists what it has to hold; a runtime-only Wine is
# refused. A make naming a goal that runs Wine in a test prefix also refuses a
# Wine before Mach9 v0.8.0 while it parses, before anything is built or cloned
# (WINE_MODESET_GOALS, below).
#
# The PE builds read two more paths with no default, each failing the build
# naming it when it is unset or points at the wrong thing:
#
#   LLVM_MINGW   an llvm-mingw install of release 20260826 or newer, the CRT,
#                import libraries and headers of every PE build, whose
#                `aarch64-w64-mingw32` sysroot carries the ARM64X CRT.
#   ARM64X_LLD   an `lld-link` of LLD 23 or newer, such as the `bin/lld-link`
#                of llvm-mingw 20261117 (LLD 23.1.6) or Homebrew's `lld`, which
#                links the ARM64X build every `make` builds.
#
# The conformance legs read one more, WINE_TESTS, the `lib/wine/tests` of
# wine-build's arm64 Wine release, whose d3d9 test binaries every leg runs:
# those of the release WINE_RELEASE pins, in the tree `wine-tests` fetches,
# unless it is given (see D3D9_TEST_* below).
#
# A shell still exporting the variables of the earlier two-Wine layout
# (WINE_X86_64, WINE_ARM64, WINE_SDK_ARM64X) or its switches (EC, ARM64) would
# otherwise build or run against a Wine it did not mean with no word about why,
# so any of them in the environment or on the command line stops the run, at
# every level: no sub-make of this file is given one. `make bench-ab` passes
# them to a BASE whose Makefile predates this layout, and to no other.
OLD_WINE_VARIABLES := $(strip $(foreach v,WINE_X86_64 WINE_ARM64 WINE_SDK_ARM64X EC ARM64,$(if $(filter environment% command%,$(origin $(v))),$(v))))
ifneq ($(OLD_WINE_VARIABLES),)
$(error these variables are no longer read: $(OLD_WINE_VARIABLES). WINE_SDK names the one Wine the PE builds, the installs and the Wine legs use, an arm64 Wine, and the ARM64X build is always built; unset them and set WINE_SDK)
endif

# SHADER_LANGUAGE of the test legs (described at MTLD3D_CONF_TEST_COMMON) is
# checked here, before a Wine is fetched or cloned and before anything is
# built. A baseline is recorded under the layer's default language only, so
# the targets that write one take no SHADER_LANGUAGE, not even the default's.
ifneq ($(SHADER_LANGUAGE),)
ifneq ($(SHADER_LANGUAGE),msl)
ifneq ($(SHADER_LANGUAGE),air)
$(error SHADER_LANGUAGE=$(SHADER_LANGUAGE): the test legs build shaders in msl or air)
endif
endif
ifneq ($(filter conformance-baseline%,$(MAKECMDGOALS)),)
$(error SHADER_LANGUAGE=$(SHADER_LANGUAGE): `make $(firstword $(filter conformance-baseline%,$(MAKECMDGOALS)))` records the baseline under the default language; run it without SHADER_LANGUAGE)
endif
endif

# 1 when the make names at least one goal and every goal it names is in the
# list $(1), empty otherwise.
only_goals = $(if $(MAKECMDGOALS),$(if $(filter-out $(1),$(MAKECMDGOALS)),,1))

# The Mach9 release (athei/mach9) whose arm64 Wine CI builds, lints, tests and
# bundles against, whose `lib/wine/tests` every conformance leg runs, and whose
# Wine is the default WINE_SDK. It is pinned here, as RUST_NIGHTLY is, for
# developers and CI alike: its `:=` ignores a WINE_RELEASE in the environment,
# and the CI actions and workflows read this line, so it keeps the form
# `WINE_RELEASE := <tag>`. A release's asset `wine-<tag>-macos-arm64-dev.tar.xz`
# unpacks to `wine/`: the runtime, the link archives of every PE architecture,
# and Wine's test binaries under `lib/wine/tests` with a VERSION file naming the
# Wine they were built from. The asset without `-dev` is the runtime alone,
# with neither tests nor link archives. `wine/` holds `wine.app`, and its
# `bin`, `lib`, `share` and `include` are relative links into
# `wine.app/Contents/SharedSupport/wine`, so the paths below read through them
# and a clone of the tree (`clone_tree`) keeps them as links. It has to be
# arm64-11.19-2 or later, the first whose winebuild writes hybrid placeholders,
# which the install requires, and v0.7.0 or later, the first with the `d3d8`
# family, whose mtld3d tree the d3d8 tests load `d3d8.dll` from, and v0.8.0 or
# later, the first whose compatdb's built-in `emulate_modeset` rule keeps the
# display mode changes of every process virtual, which the test legs rely on
# (configure-test-prefix). v0.9.2 needs macOS 27 and carries
# wine-12.0-rc3-240-gc8d00efb0e.
#
# The tag names the release and the baseline's `# Wine:` header the
# `wine --version` of the Wine its tests came from, the first line of their
# VERSION; a gating run holds that version against the header and refuses
# tests of another. So the pin moves in one change with a re-record: the new
# tag, `make conformance-baseline`, which fetches the new release and writes
# its tests' version into the header, and the `Sites:` tokens of
# unix/conformance/CONFORMANCE.md renumbered to match.
WINE_RELEASE := v0.9.2
WINE_RELEASE_ASSET = https://github.com/athei/mach9/releases/download/$(WINE_RELEASE)/wine-$(WINE_RELEASE)-macos-arm64-dev.tar.xz

# Where the `wine/` tree of each release fetched is kept, one directory per tag:
# in the directory every worktree of this repository shares, where
# ISOLATED_REGISTRY is too, so one download serves every checkout, git never
# lists it, and `make clean`, which removes cargo output, leaves it. The one
# tree serves as the default WINE_SDK and, with its `lib/wine/tests`, as the
# default WINE_TESTS whatever Wine WINE_SDK names, so the release is downloaded
# and kept once. A release that is no longer pinned stays until removed by
# hand. Both are empty when git does not answer, and WINE_SDK and WINE_TESTS
# then have to be given.
WINE_RELEASE_CACHE := $(patsubst %,%/mtld3d-mach9,$(shell git rev-parse --path-format=absolute --git-common-dir 2>/dev/null))
WINE_RELEASE_TREE := $(if $(WINE_RELEASE_CACHE),$(WINE_RELEASE_CACHE)/$(WINE_RELEASE))

# Whether $(1) holds the tests every conformance leg runs: both d3d9_test.exe,
# the i386 d3d8_test.exe and a VERSION whose first line is a `wine --version`
# string.
wine_tests_complete = [ -f $(1)/i386-windows/d3d9_test.exe ] && [ -f $(1)/x86_64-windows/d3d9_test.exe ] && \
	[ -f $(1)/i386-windows/d3d8_test.exe ] && \
	head -n 1 $(1)/VERSION 2>/dev/null | grep -q '^wine-'
# Whether the Wine root $(1) holds the three tools and the mtld3d tree; the
# rest of what a build needs WINE_SDK_REQUIRE checks before it builds.
wine_tree_complete = [ -x $(1)/bin/wine ] && [ -x $(1)/bin/wineserver ] && [ -x $(1)/bin/winebuild ] && \
	[ -d $(1)/lib/wine/d3d9/mtld3d ]
# A release tree as the fetch takes it. `make install` and the test legs write
# into the tree when it is WINE_SDK, which changes none of these, so a tree an
# install changed still counts as complete and is never fetched again.
wine_release_complete = $(call wine_tree_complete,$(1)) && $(call wine_tests_complete,$(1)/lib/wine/tests)

# Fetch the `wine/` of WINE_RELEASE's asset into WINE_RELEASE_TREE; with a
# complete tree in place it does nothing and prints nothing. One shell line,
# which `wine-tests` and `setup-wine` run as a recipe and the default WINE_SDK
# below through `$(shell)`. The download takes curl, as `setup-nextest` and the
# CI actions do, and the asset is unpacked into a directory of its own beside
# the cache that is removed however the line ends. All of it is unpacked, not
# `wine/` alone, so a tar that fails (a corrupt download, a full disk) is told
# apart from an asset that holds no `wine/`. The tree is taken only when it is
# complete, and only then renamed into place, so a failed or cut-short fetch
# leaves nothing a later run reads as the tree: a `.fetch-*` directory a killed
# fetch leaves behind is never read, and nothing prunes it. The rename
# moves the tree into the cache directory under the tag's name, which rename(2)
# refuses when the tag's directory already exists, so of two checkouts fetching
# at once the first rename wins, the second copy goes with its fetch directory,
# and the check that follows judges what is in place: a tag directory there
# that is incomplete is reported for removal, and no tag directory at all means
# the rename failed for another reason, such as a cache directory it cannot
# write. A tree in place is never replaced.
define WINE_RELEASE_FETCH
tree='$(WINE_RELEASE_TREE)' ; \
if ! { $(call wine_release_complete,"$$tree") ; }; then \
	[ -n '$(WINE_RELEASE_CACHE)' ] || { echo "Mach9 $(WINE_RELEASE): git names no directory to keep its Wine in; WINE_SDK can name an arm64 Wine, and WINE_TESTS the lib/wine/tests of $(WINE_RELEASE)" >&2 ; exit 2 ; } ; \
	echo "==> Mach9 $(WINE_RELEASE): fetching $(WINE_RELEASE_ASSET) into $$tree" ; \
	mkdir -p '$(WINE_RELEASE_CACHE)' && fetch=$$(mktemp -d '$(WINE_RELEASE_CACHE)/.fetch-$(WINE_RELEASE).XXXXXX') || exit 2 ; \
	trap 'rm -rf "$$fetch"' EXIT ; \
	curl -fsSL -o "$$fetch/asset.tar.xz" '$(WINE_RELEASE_ASSET)' || { echo "Mach9 $(WINE_RELEASE): downloading $(WINE_RELEASE_ASSET) failed; nothing was kept" >&2 ; exit 2 ; } ; \
	tar -xJf "$$fetch/asset.tar.xz" -C "$$fetch" || { echo "Mach9 $(WINE_RELEASE): unpacking $(WINE_RELEASE_ASSET) failed; nothing was kept" >&2 ; exit 2 ; } ; \
	rm -f "$$fetch/asset.tar.xz" ; \
	[ -d "$$fetch/wine" ] || { echo "Mach9 $(WINE_RELEASE): $(WINE_RELEASE_ASSET) unpacks no wine/; nothing was kept" >&2 ; exit 2 ; } ; \
	$(call wine_tree_complete,"$$fetch/wine") || { echo "Mach9 $(WINE_RELEASE): the wine/ of $(WINE_RELEASE_ASSET) lacks bin/wine, bin/wineserver, bin/winebuild or lib/wine/d3d9/mtld3d; nothing was kept" >&2 ; exit 2 ; } ; \
	$(call wine_tests_complete,"$$fetch/wine/lib/wine/tests") || { echo "Mach9 $(WINE_RELEASE): the lib/wine/tests of $(WINE_RELEASE_ASSET) lack a VERSION naming a Wine version, a d3d9_test.exe or the i386 d3d8_test.exe; nothing was kept" >&2 ; exit 2 ; } ; \
	mv "$$fetch/wine" "$$fetch/$(WINE_RELEASE)" && \
	{ mv "$$fetch/$(WINE_RELEASE)" '$(WINE_RELEASE_CACHE)/' 2>/dev/null || true ; } ; \
	$(call wine_release_complete,"$$tree") || { if [ -d "$$tree" ]; then \
		echo "Mach9 $(WINE_RELEASE): $$tree holds an incomplete tree; remove it and run again" >&2 ; else \
		echo "Mach9 $(WINE_RELEASE): the tree could not be moved into place at $$tree; nothing was kept" >&2 ; fi ; \
		exit 2 ; } ; \
fi
endef

# The release identity of this checkout, the same expression
# `unix/shared/build.rs` stamps into the binaries, including the fallback to
# `unknown` outside a checkout, so the two cannot drift. The release version
# lives only in the `vX.Y.Z` tag, so `unknown` is a build with no release
# identity.
BUILD_ID := $(shell git describe --tags --always --match 'v[0-9]*' 2>/dev/null || echo unknown)

# A bundle whose BUILD_ID is empty or `unknown` names no release, so its
# archives could not be paired with a log or a tag. The refusal comes while
# the Makefile is read, before the default WINE_SDK below is fetched and before
# the production build. No target has `bundle` or `bundle-native-d3d` as a
# prerequisite, so the command line's goals are the only way to them. A bare
# commit hash, the stamp of a checkout with no `v[0-9]*` tag in reach, passes.
ifneq ($(filter bundle bundle-native-d3d,$(MAKECMDGOALS)),)
ifeq ($(filter-out unknown,$(BUILD_ID)),)
$(error $(filter bundle bundle-native-d3d,$(MAKECMDGOALS)): the build identity is '$(BUILD_ID)'; the release version comes from a vX.Y.Z tag, so bundle from a git checkout that has the tags)
endif
endif

# The goals that read nothing in WINE_SDK: the native build's, those that
# format, audit, clean or set up, `setup-wine` among them, which fetches the
# pinned release itself, `fetch`, which runs only `cargo fetch`, the two
# Makefile tests, whose scripts name every Wine their makes use,
# `clock-measure-report` and `test-clock-measure`, which read logs and run a
# stand-in Wine, `test-notproton`, which packs stand-in binaries, and the
# host-native unit tests, whose crates link nothing of Wine. A make naming only
# these runs with WINE_SDK unset and fetches nothing for it.
WINE_FREE_GOALS := native-d3d clippy-native-d3d doc-native-d3d test-e2e-native-d3d bundle-native-d3d \
	fmt fmt-check audit clean clean-isolated clean-isolated-orphans clean-bench-ab \
	upgrade upgrade-incompat setup setup-rust setup-nextest setup-dev setup-wine fetch \
	test-isolation test-e2e-discovery clock-measure-report test-clock-measure test-notproton \
	test-unit test-unit-perf test-unit-random test-unit-faults

# The default WINE_SDK, fetched here at parse time rather than by a recipe: the
# Makefile reads WINE_SDK while it parses (WINE_SDK_IDENTITY, the ISOLATED=1
# clone, the tool paths, the d3d8 rule), so the tree has to exist before any of
# that, on a first run too. The fetch's output goes to stderr, since `$(shell)`
# keeps stdout, so its one `==>` line shows while it downloads. It runs under
# `make -n` too, as the ISOLATED=1 clone does.
#
# Under CI it refuses instead: every CI job that needs WINE_SDK gets it from
# the prepare or runner action, which download the release once into CI's
# cache, so a job without it is missing that action, which a download per job
# would hide.
ifeq ($(strip $(WINE_SDK)),)
ifneq ($(call only_goals,$(WINE_FREE_GOALS)),1)
ifdef CI
$(error WINE_SDK is not set under CI; the prepare and runner actions (.github/actions) set it to the pinned release they download, and the Makefile does not fetch it there)
endif
ifneq ($(shell { $(WINE_RELEASE_FETCH) ; } >&2 && echo ok),ok)
$(error WINE_SDK is not set, and its default, the arm64 Wine of Mach9 $(WINE_RELEASE), could not be fetched; WINE_SDK can name an arm64 Wine tree (holding bin/wine and lib/wine) instead)
endif
override WINE_SDK := $(WINE_RELEASE_TREE)
endif
endif

# Clone the directory tree $(1) to $(2), cheapest mechanism first. On one APFS
# volume clonefile(2) takes a directory and clones the whole hierarchy in a
# single call, so the cost is the call and not the file count, where `cp -c -R`
# asks for a clone per file and pays for the walk: 12 GB over 88000 files is
# under a second against eleven. No stock command line tool exposes the
# directory form, hence python3 and ctypes. A source on another volume fails
# with EXDEV and one on a volume that is not APFS cannot clone at all, which is
# what the two `cp` fallbacks are for, the second of them copying the bytes.
# Prints nothing on stdout, so `$(shell ...)` can call it.
#
# Copying a single file takes `cp -c` instead: one clonefile(2) for the one
# file, and cp itself falls back to a byte copy when the destination is on
# another volume or on a volume that cannot clone.
define clone_tree
{ mkdir -p $$(dirname $(2)) && { python3 -c 'import ctypes, sys; lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib"); lib.clonefile.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32); sys.exit(0 if lib.clonefile(sys.argv[1].encode(), sys.argv[2].encode(), 0) == 0 else 1)' $(1) $(2) 2>/dev/null || { rm -rf $(2); cp -c -R $(1) $(2) 2>/dev/null; } || { rm -rf $(2); cp -R $(1) $(2); }; }; }
endef

# ISOLATED=1 runs every install-bearing target against a private clone of the
# Wine inside this checkout: the Wine the tools come from, the tree the builds
# install into and the prefix the tests boot all move under `.wine-isolated`,
# so parallel worktrees, and the game bundle a maintainer is playing from,
# never see each other's builds. `clone_tree` seeds both for free on the same
# volume: the Wine from `WINE_SDK` into `sdk`, the prefix from the ambient
# `WINEPREFIX` (or `~/.wine`) so no prefix boots from scratch; each clone is
# made once and reused, and `clean-isolated` removes them. Without the knob,
# `make install` and every test leg keep targeting the shared trees, which is
# how the game gets a build. `make bench-ab` sets up one tree of its own for
# both its legs and refuses it.
ISOLATED_ROOT := $(CURDIR)/.wine-isolated

# Where a checkout records that it has an isolated environment: one line per
# checkout root, in the one directory every worktree of this repository shares,
# so `clean-isolated-orphans` can still find an environment whose checkout is
# not beside the others and whose server is no longer running. Empty when git
# does not answer, and every use of it is quoted, so nothing is read or written
# then. Two checkouts registering at once can only ever duplicate a line, which
# the reader folds away.
ISOLATED_REGISTRY := $(patsubst %,%/mtld3d-isolated-roots,$(shell git rev-parse --path-format=absolute --git-common-dir 2>/dev/null))

# Cleaning is the one goal that must not make what it is about to delete: the
# clones below are seeded at parse time, before any recipe runs, so `make
# ISOLATED=1 clean-isolated` would re-clone the Wine and the prefix and then
# remove them. Skipped only when every goal named is one of the cleaners, so a
# mixed command line still gets its clones.
ISOLATED_CLEANING := $(call only_goals,clean-isolated clean-isolated-orphans clean-bench-ab)

# Checked before the clones below are made, which the cleanup at the start of
# the target would delete from under the Wine this invocation names.
ifneq ($(filter 1,$(ISOLATED)),)
ifneq ($(filter bench-ab clock-measure-ab,$(MAKECMDGOALS)),)
$(error `make $(firstword $(filter bench-ab clock-measure-ab,$(MAKECMDGOALS)))` sets up an isolated tree of its own for both its legs; run it without ISOLATED=1)
endif
endif

# What a target that builds, lints, documents or sets up a tree from WINE_SDK
# checks first, so that a Wine that cannot serve is named instead of surfacing
# as a build-script, link or loader error: the three tools, the link archives
# of each PE architecture the builds link, the compatdb.so that loads the
# mtld3d tree, that tree itself and the ARM64X `libntdll.a` the ARM64X link
# takes. A runtime-only Wine, such as CrossOver's, has no winebuild or
# archives, and an x86_64 Wine has no compatdb.so. One shell line that exits 2
# with a message on the first thing missing.
WINE_SDK_FILES := lib/wine/aarch64-unix/compatdb.so lib/wine/i386-windows/libwinecrt0.a \
	lib/wine/aarch64-windows/libwinecrt0.a lib/wine/aarch64-windows/libntdll.a
WINE_SDK_KIND  := a wine-build arm64 Wine built with its link libraries (an x86_64 Wine holds lib/wine/x86_64-unix and cannot run the ARM64X build)
define WINE_SDK_REQUIRE
for tool in wine wineserver winebuild; do \
	[ -x '$(WINE_SDK)/bin/'$$tool ] || { echo "WINE_SDK=$(WINE_SDK) has no bin/$$tool; it names $(WINE_SDK_KIND)" >&2; exit 2; }; \
done; \
for file in $(WINE_SDK_FILES); do \
	[ -f '$(WINE_SDK)/'$$file ] || { echo "WINE_SDK=$(WINE_SDK) holds no $$file; it names $(WINE_SDK_KIND), which carries it" >&2; exit 2; }; \
done; \
[ -d '$(WINE_SDK)/lib/wine/d3d9/mtld3d' ] || { echo "WINE_SDK=$(WINE_SDK) has no lib/wine/d3d9/mtld3d tree; it names a wine-build arm64 Wine, which loads mtld3d from there" >&2; exit 2; }
endef

# Whether the Wine tree $(1) is Mach9 v0.8.0 or later, whose compatdb's
# built-in `emulate_modeset` rule keeps the tests' mode-sets off the physical
# display, since the test prefix sets no EmulateModeset. The check is the
# capability itself: compatdb.so names its `emulate_modeset` key, which no
# earlier Mach9 knows, and a Wine without compatdb.so, such as CrossOver's,
# has no such rule at all. A version would not do: a Mach9 tree holds no file
# naming its release, and the Wine version it carries says nothing about
# compatdb. WINE_MODESET_REQUIRE is the same check as one shell line that
# exits 2 with a message when it fails; `configure-test-prefix` runs it on the
# tree of its loader, and the parse-time check below on WINE_SDK.
WINE_MODESET_RELEASE := v0.8.0
WINE_MODESET_KNOWN = grep -qF emulate_modeset "$(1)/lib/wine/aarch64-unix/compatdb.so" 2>/dev/null
define WINE_MODESET_REQUIRE
$(call WINE_MODESET_KNOWN,$(1)) || { echo "$(1) is no Mach9 $(WINE_MODESET_RELEASE) or later: it has no lib/wine/aarch64-unix/compatdb.so that knows the emulate_modeset rule, which keeps the test legs' mode-sets off the display; the test, conformance and benchmark legs and clock-measure need Mach9 $(WINE_MODESET_RELEASE) or later" >&2; exit 2; }
endef

# The goals that run Wine in a test prefix. A make naming one refuses a
# WINE_SDK before Mach9 v0.8.0 here, while it parses: before make runs any
# prerequisite that builds or installs, before the ISOLATED=1 clone below, and
# before `bench-ab` and `clock-measure-ab` add their base worktree or a leg
# clones its tree. A tree that is not even what WINE_SDK_REQUIRE asks for, a
# missing one included, is named by that check's message instead, which is
# read only when the modeset check fails. Only the top-level make checks: the
# one sub-make of these goals this file runs, a `conformance-baseline` leg,
# has a parent that checked. `configure-test-prefix` still checks the tree of
# the loader it runs, which covers a WINE_LOADER given apart from WINE_SDK and
# a make started by another make.
WINE_MODESET_GOALS := test test-e2e-i686 test-e2e-x86_64 test-e2e-arm64 bench bench-ab \
	clock-measure clock-measure-ab conformance conformance-%
ifeq ($(MAKELEVEL),0)
ifneq ($(filter $(WINE_MODESET_GOALS),$(MAKECMDGOALS)),)
WINE_MODESET_REFUSAL := $(shell { $(call WINE_MODESET_KNOWN,$(WINE_SDK)) || { $(WINE_SDK_REQUIRE) ; $(call WINE_MODESET_REQUIRE,$(WINE_SDK)) ; } ; } 2>&1 >/dev/null)
ifneq ($(WINE_MODESET_REFUSAL),)
$(error $(WINE_MODESET_REFUSAL))
endif
endif
endif

# Fails unless the Wine root $(1) is one mtld3d installs into: an arm64 Wine,
# whose `lib/wine` holds `aarch64-unix`, with the mtld3d subtree of a
# wine-build arm64 bundle. An x86_64 Wine is named as one, since it cannot run
# the ARM64X build. The isolated clone's record and every install leaf read a
# Wine through it.
define WINE_ARM64_CHECK
if [ ! -d "$(1)/lib/wine/aarch64-unix" ]; then \
	if [ -d "$(1)/lib/wine/x86_64-unix" ]; then echo "$(1) is an x86_64 Wine (it holds lib/wine/x86_64-unix); mtld3d installs only into an arm64 Wine, one holding lib/wine/aarch64-unix" >&2 ; \
	else echo "$(1) has no lib/wine/aarch64-unix, so it is no arm64 Wine tree to install into" >&2 ; fi ; \
	exit 2 ; \
fi ; \
[ -d "$(1)/lib/wine/d3d9/mtld3d" ] || { echo "$(1) is an arm64 Wine without lib/wine/d3d9/mtld3d; the only arm64 layout mtld3d installs into is that of a wine-build arm64 bundle" >&2 ; exit 2 ; }
endef

# What a clone of WINE_SDK records it was taken from: the Wine's absolute path,
# `aarch64` when WINE_ARM64_CHECK accepts it (`unread` otherwise), and the
# inode and modification time of its `bin/wineserver`, which a redeploy of the
# Wine replaces and an install into it leaves alone. Read before ISOLATED=1
# points WINE_SDK at the clone.
WINE_SDK_SOURCE_HOST := $(shell { $(call WINE_ARM64_CHECK,$(WINE_SDK)) ; echo aarch64 ; } 2>/dev/null)
WINE_SDK_IDENTITY := $(abspath $(WINE_SDK)) $(or $(WINE_SDK_SOURCE_HOST),unread) \
	$(or $(shell stat -f %i:%m '$(WINE_SDK)/bin/wineserver' 2>/dev/null),none)

ifeq ($(ISOLATED),1)
# Only a make of WINE_FREE_GOALS gets here without WINE_SDK, and those install
# nothing, so there is nothing to clone or to isolate. The cleaners clone
# nothing either and only remove the clones, which needs no WINE_SDK.
ifeq ($(strip $(WINE_SDK)),)
ifneq ($(ISOLATED_CLEANING),1)
$(error ISOLATED=1 clones WINE_SDK, which is not set; the goals that read nothing in it ($(WINE_FREE_GOALS)) install nothing and run without ISOLATED=1)
endif
endif
ISOLATED_PREFIX_SOURCE := $(or $(WINEPREFIX),$(HOME)/.wine)
ifneq ($(ISOLATED_CLEANING),1)
# The clone is made once, with its record beside it, and reused only while the
# record still names WINE_SDK as it is now: a clone of another Wine, or of this
# one before a redeploy, would build against and run its own Wine. A sub-make
# of an isolated run is handed the clone itself as WINE_SDK and has nothing to
# check.
ifneq ($(abspath $(WINE_SDK)),$(abspath $(ISOLATED_ROOT)/sdk))
ifneq ($(wildcard $(ISOLATED_ROOT)/sdk),)
ISOLATED_SDK_RECORD := $(strip $(shell cat '$(ISOLATED_ROOT)/sdk.source' 2>/dev/null))
ifneq ($(ISOLATED_SDK_RECORD),$(WINE_SDK_IDENTITY))
$(error ISOLATED=1: $(ISOLATED_ROOT)/sdk was cloned from [$(or $(ISOLATED_SDK_RECORD),a Wine it has no record of)], and WINE_SDK is now [$(WINE_SDK_IDENTITY)]; `make clean-isolated` removes the clones, and the next ISOLATED=1 run clones WINE_SDK again)
endif
else
$(shell $(call clone_tree,$(WINE_SDK),$(ISOLATED_ROOT)/sdk) && printf '%s\n' '$(WINE_SDK_IDENTITY)' > '$(ISOLATED_ROOT)/sdk.source')
endif
endif
$(shell [ -d $(ISOLATED_ROOT)/prefix ] || [ ! -d $(ISOLATED_PREFIX_SOURCE) ] || $(call clone_tree,$(ISOLATED_PREFIX_SOURCE),$(ISOLATED_ROOT)/prefix))
$(if $(ISOLATED_REGISTRY),$(shell grep -qxF '$(CURDIR)' '$(ISOLATED_REGISTRY)' 2>/dev/null || echo '$(CURDIR)' >> '$(ISOLATED_REGISTRY)'))
endif
override WINE_SDK := $(ISOLATED_ROOT)/sdk
override WINE_INSTALL_DIR := $(WINE_SDK)
override WINEPREFIX := $(ISOLATED_ROOT)/prefix
export WINEPREFIX
$(info ==> ISOLATED=1: WINE_SDK=$(WINE_SDK) WINE_INSTALL_DIR=$(WINE_INSTALL_DIR) WINEPREFIX=$(WINEPREFIX))
endif

# `windows/shim/build.rs` reads it for the link archives of whichever PE target
# it builds for.
export WINE_SDK

# The prefix the test legs boot, named unconditionally: ISOLATED=1 points it at
# the clone above, otherwise it is the ambient `WINEPREFIX` or Wine's default.
# `configure-test-prefix` serialises on a lock file inside it, so the legs that
# share one prefix are exactly the legs that contend for it, and two checkouts
# with their own clones never wait on each other.
TEST_PREFIX      := $(or $(WINEPREFIX),$(HOME)/.wine)
TEST_PREFIX_LOCK := $(TEST_PREFIX)/.mtld3d-configure.lock

# The Wine tools this Makefile runs, named by absolute path out of WINE_SDK.
# Not found on PATH, and NOT by exporting one either: make execs a simple
# recipe line itself rather than through a shell, and that lookup reads make's
# own environment, so a PATH exported here is never consulted, so a bare name
# only resolves on a machine whose shell already has the Wine on PATH. The
# loader needs no PATH of its own; it finds wineserver and its libraries
# relative to its own location. The legs that run in a tree of their own name
# that tree's `wine` and `wineserver`.
#
# Neither name is one Wine or its tools read: the loader takes `WINESERVER`
# from its environment and winetricks takes `WINE`, and a variable given on a
# sub-make's command line reaches the environment of every recipe it runs.
#
# Every `winebuild --fake-module` names its target with `-b`. Without one,
# winebuild builds for the platform it runs on, which an arm64 winebuild
# refuses for a fake module ("Non-PE builds are not supported").
WINE_LOADER := $(WINE_SDK)/bin/wine
WINEBUILD   := $(WINE_SDK)/bin/winebuild
WINE_SERVER := $(WINE_SDK)/bin/wineserver

# Distribution bundles default to the production profile; PROD=0 overrides
# for a quick release-profile bundle. So do `make bench` and `make bench-host`:
# `release` carries debug assertions, whose checks would be most of what they
# measure. The default holds for every goal of the invocation, so each runs
# alone: beside `test` it would build the suite's layer without debug
# assertions.
ifneq ($(filter bundle bundle-native-d3d,$(MAKECMDGOALS)),)
PROD ?= 1
endif
ifneq ($(filter bench,$(MAKECMDGOALS)),)
ifneq ($(filter-out bench,$(MAKECMDGOALS)),)
$(error `make bench` runs alone: its PROD=1 default would also apply to $(filter-out bench,$(MAKECMDGOALS)))
endif
PROD ?= 1
endif
# `make bench-ab` compares two builds of the profile the numbers are measured
# in, production with the perf summary, and both legs build exactly that: a
# leg of another profile would put the difference between the profiles into
# every verdict. So the defaults are fixed rather than defaults.
ifneq ($(filter bench-ab,$(MAKECMDGOALS)),)
ifneq ($(filter-out bench-ab,$(MAKECMDGOALS)),)
$(error `make bench-ab` runs alone: its PROD=1 PERF=1 would also apply to $(filter-out bench-ab,$(MAKECMDGOALS)))
endif
PROD ?= 1
PERF ?= 1
ifneq ($(PROD) $(PERF),1 1)
$(error `make bench-ab` builds both legs with PROD=1 PERF=1; PROD=$(PROD) PERF=$(PERF) would compare another profile)
endif
endif
ifneq ($(filter bench-host,$(MAKECMDGOALS)),)
ifneq ($(filter-out bench-host,$(MAKECMDGOALS)),)
$(error `make bench-host` runs alone: its PROD=1 default would also apply to $(filter-out bench-host,$(MAKECMDGOALS)))
endif
PROD ?= 1
endif
# `make clock-measure` measures the build that ships, as `make bench` does,
# and `make clock-measure-ab` builds both legs in it alone, without the perf
# summary, for the reason `make bench-ab` fixes its own.
ifneq ($(filter clock-measure,$(MAKECMDGOALS)),)
ifneq ($(filter-out clock-measure,$(MAKECMDGOALS)),)
$(error `make clock-measure` runs alone: its PROD=1 default would also apply to $(filter-out clock-measure,$(MAKECMDGOALS)))
endif
PROD ?= 1
endif
ifneq ($(filter clock-measure-ab,$(MAKECMDGOALS)),)
ifneq ($(filter-out clock-measure-ab,$(MAKECMDGOALS)),)
$(error `make clock-measure-ab` runs alone: its PROD=1 would also apply to $(filter-out clock-measure-ab,$(MAKECMDGOALS)))
endif
PROD ?= 1
ifneq ($(strip $(PROD) $(filter-out 0,$(PERF))),1)
$(error `make clock-measure-ab` builds both legs with PROD=1 and no perf summary; PROD=$(PROD) PERF=$(PERF) would compare another profile)
endif
endif

ifeq ($(PROD),1)
PROFILE  := production
$(info ==> PROD=1: cargo profile `production` (fat LTO + codegen-units=1))
# Production carries no debug assertions, Rust or C/C++ (docs/CONVENTIONS.md,
# "Production carries no debug assertions"). The cargo profile turns off
# `debug-assertions`; this turns off `assert` in the C, C++ and Objective-C that
# build scripts compile through cc-rs (snmalloc-sys in the PE DLLs and the Unix
# dylib, zstd-sys and the delegate forward in the Unix dylib), for every target
# of both workspaces. cc-rs appends the plain `CFLAGS` / `CXXFLAGS` to
# the `CFLAGS_<target>` values in the `.cargo/config.toml` files, so the
# per-target flags there stay. The plain names and not `TARGET_CFLAGS`: cc-rs
# reads `HOST_CFLAGS` instead when the target is the build machine's own, as
# aarch64-apple-darwin is on an Apple Silicon Mac. `override` keeps a `CFLAGS`
# given on the command line from replacing the flag instead of receiving it. The
# filter keeps a nested make from adding the flag twice, which would change the
# variable and rebuild every C dependency. `PRODUCTION_ASSERT_GATE` below checks
# the result.
ifeq ($(filter -DNDEBUG,$(CFLAGS)),)
override CFLAGS += -DNDEBUG
endif
ifeq ($(filter -DNDEBUG,$(CXXFLAGS)),)
override CXXFLAGS += -DNDEBUG
endif
export CFLAGS CXXFLAGS
else
PROFILE  := release
endif

ifeq ($(CRUMB),1)
export MTLD3D_CRUMB := 1
$(info ==> CRUMB=1: cfg(mtld3d_crumb) breadcrumb ring buffer enabled)
endif

ifeq ($(PERF),1)
export MTLD3D_PERF := 1
$(info ==> PERF=1: cfg(perf_tracking) compile-time perf telemetry enabled)
else ifeq ($(PERF),0)
export MTLD3D_PERF := 0
endif

# Frame pointers are opt-in: the toolchain default decides for a normal build,
# and FP=1 forces them on for the guest-pc sampling profiler, whose stack walks
# follow the guest frame-pointer chain, and without them every walk stops at
# the leaf, so a profile captured on an end-user machine cannot attribute cost
# to callers. Applies to the PE and unix builds alike; on aarch64 it changes
# nothing, the platform ABI mandates a frame pointer there.
#
# Written as a `cfg(all())` entry (matches every target) rather than a
# `RUSTFLAGS` environment variable: cargo joins rustflags arrays across config
# sources, and joins the cfg table with the triple table, so this ADDS to the
# flags each `.cargo/config.toml` pins per target (target-cpu, target features,
# linker search paths) where `RUSTFLAGS` would replace them wholesale.
#
# Build-script C/C++ is not covered; see the note on `-fno-omit-frame-pointer`
# in `windows/.cargo/config.toml`.
ifeq ($(FP),1)
$(info ==> FP=1: frame pointers forced (guest stack walks for the sampling profiler))
FRAME_POINTERS := --config 'target."cfg(all())".rustflags=["-C","force-frame-pointers=yes"]'
endif

# Which toolchains to use. Stable floats for a developer, who tracks it and
# whose `rustc -V` is allowed to differ from anyone else's, and CI pins it to an
# exact version (see .github/workflows/ci.yml), because clippy runs nursery +
# pedantic with warnings denied, so a new release landing on a runner image
# would otherwise redden a run nobody here touched. Nightly runs only rustfmt
# and is pinned here for everyone, CI included, because formatting must come
# out identical for a developer and for CI. Its `:=` ignores a RUST_NIGHTLY in
# the environment; only one given on the make command line overrides it.
#
# Every cargo and rustc line below names its toolchain with rustup's `+` syntax,
# so the choice is visible where it is used and lives in no environment variable.
# It is also the only form that outranks an ambient RUSTUP_TOOLCHAIN, so a shell
# that pins one cannot silently redirect a build here. The cost is that a cargo
# line added later has to carry the prefix too.
RUST_STABLE  ?= stable
RUST_NIGHTLY := nightly-2026-10-11

# nextest runs the host-native unit tests and comes as a prebuilt universal
# binary (`setup-nextest`) rather than through `cargo install`, which saves a
# build machine the compile. `latest` floats for a developer; ci.yml pins a
# version. The end-to-end suite does not use it: its runner is `unix/e2e`.
NEXTEST_VERSION ?= latest

PE_i386     := i686-pc-windows-msvc
# The x64 e2e test binaries, which an arm64 Wine runs as ARM64EC processes
# against the ARM64X build. No DLL of this checkout is built for it.
PE_x64      := x86_64-pc-windows-msvc
# The two halves of the ARM64X DLLs, which serve an arm64 Wine: the EC half
# runs natively in x64 processes, the ARM64 half in arm64 ones.
PE_arm64    := aarch64-pc-windows-msvc
PE_arm64ec  := arm64ec-pc-windows-msvc

# llvm-mingw, which LLVM_MINGW names (top of this file), is the CRT, the
# import libraries and the headers of every PE build: the DLLs link against it
# here (`windows-i686`, `windows-arm64x`), and the end-to-end test executables
# through their build script (`windows/tests/build.rs`), which reads
# LLVM_MINGW for that. The C and C++ that build scripts compile for a PE
# target (snmalloc-sys, and zstd-sys in the e2e test executables) is compiled
# by the install's own clang, named here because cargo's config cannot name a
# path to the install, for the install's own target, which
# `windows/.cargo/config.toml` gives it: that clang finds its headers and
# libc++ in the install by itself. cc-rs takes the compiler of a target from
# `CC_<target>` and `CXX_<target>`, with the target's dashes as underscores.
PE_CC  := $(LLVM_MINGW)/bin/clang
PE_CXX := $(LLVM_MINGW)/bin/clang++
export LLVM_MINGW
export CC_i686_pc_windows_msvc     := $(PE_CC)
export CC_x86_64_pc_windows_msvc   := $(PE_CC)
export CC_aarch64_pc_windows_msvc  := $(PE_CC)
export CC_arm64ec_pc_windows_msvc  := $(PE_CC)
export CXX_i686_pc_windows_msvc    := $(PE_CXX)
export CXX_x86_64_pc_windows_msvc  := $(PE_CXX)
export CXX_aarch64_pc_windows_msvc := $(PE_CXX)
export CXX_arm64ec_pc_windows_msvc := $(PE_CXX)
# The header the C++ of the ARM64EC half reads first, which says why; a path
# into the checkout, which cargo's config cannot name either. cc-rs adds it to
# the target's flags in `windows/.cargo/config.toml`.
export CXXFLAGS_arm64ec_pc_windows_msvc := -include $(CURDIR)/windows/snmalloc_arm64ec.h
# The variables above that a build in another checkout must not inherit: the
# base leg of `make bench-ab` builds a BASE whose Makefile may predate them,
# with compilers and flags of its own, and the header names this checkout.
PE_CC_EXPORTS := $(foreach v,CC CXX,$(foreach t,i686 x86_64 aarch64 arm64ec,$(v)_$(t)_pc_windows_msvc)) \
	CXXFLAGS_arm64ec_pc_windows_msvc

# Release/Wine target for the unix half. Wine picks the `.so` out of
# `lib/wine/<cpu>-unix` by the arch of the Wine build that loads it, and the
# arm64 Wine loads it from `aarch64-unix` for every PE build.
UNIX_TARGET_arm64  := aarch64-apple-darwin
UNIX_WINEDIR_arm64 := aarch64-unix
# Native host target for unit tests + clippy: whatever this machine is
# (aarch64-apple-darwin on Apple Silicon). Expanded where it is used rather
# than up front, so a test runner that replays a staged build (`STAGE=`,
# below) and has no rustc at all still parses this file.
UNIX_NATIVE_TARGET  = $(shell rustc +$(RUST_STABLE) -vV | sed -n 's/^host: //p')


OUT_i386       := windows/target/$(PE_i386)/$(PROFILE)
OUT_arm64      := windows/target/$(PE_arm64)/$(PROFILE)
OUT_arm64ec    := windows/target/$(PE_arm64ec)/$(PROFILE)
OUT_arm64x     := windows/target/arm64x/$(PROFILE)
OUT_unix_arm64 := unix/target/$(UNIX_TARGET_arm64)/$(PROFILE)

# The stage is everything a test machine needs: the PE builds, the unix `.so`,
# the e2e test binaries per PE arch, the native `libd3d9.dylib` with the macOS
# e2e test binary beside it, and the e2e and conformance runners.
# `STAGE=<dir>` points the install, e2e and conformance targets at an unpacked
# stage instead of a build: the OUT_* dirs become the staged ones, the build
# prerequisites drop, and both runners are the staged binaries, run against the
# staged test binaries.
#
# It comes in two halves that share STAGE_DIR and hold disjoint directories of
# it: `stage-build` the layer and the runners (STAGE_BUILD_DIRS), `stage-tests`
# the e2e test binaries and the native build its macOS binary tests
# (STAGE_TESTS_DIRS). CI builds the halves on two
# machines; an e2e machine unpacks both tars into one directory, a conformance
# machine only `stage-build`'s, and each runs its suite with no toolchain of
# its own. Locally `make stage` builds both halves and packs the complete
# stage into one tar, which a slow or old machine can run the suites from
# against a build made elsewhere.
# Before its recipe builds or copies anything, each half removes its own
# directories, its own tar and the complete tar, and nothing else:
# `stage-build` as its first recipe line, once its prerequisite `all` has
# built the layer, and `stage-tests` after its three requirement checks. So
# either may run first, and a half that fails after that removal leaves no
# complete tar of an earlier run behind. What stops a half before it leaves an
# earlier complete tar in place: a failed requirement check of `stage-tests`,
# or a failure in its prerequisite `native-d3d` or in `all`.
STAGE_DIR := $(CURDIR)/windows/target/stage
STAGE_OUT := $(CURDIR)/windows/target/mtld3d-stage.tar
STAGE_BUILD_OUT := $(CURDIR)/windows/target/mtld3d-stage-build.tar
STAGE_TESTS_OUT := $(CURDIR)/windows/target/mtld3d-stage-tests.tar
STAGE_BUILD_DIRS := i386-windows aarch64-windows $(UNIX_WINEDIR_arm64) e2e conformance
STAGE_TESTS_DIRS := tests native-d3d
ifdef STAGE
OUT_i386       := $(STAGE)/i386-windows
OUT_arm64x     := $(STAGE)/aarch64-windows
OUT_unix_arm64 := $(STAGE)/$(UNIX_WINEDIR_arm64)
endif

# Wine's own d3d9 test binaries, which run against our builtin `d3d9.dll` in
# the Wine `make install` puts it into. Every leg runs one test build, the one
# wine-build's arm64 Wine release publishes under its `lib/wine/tests`: the
# baseline and CONFORMANCE.md name a site by its `file:line`, which moves
# between Wine versions, so one classification list can only serve one build
# of the tests. WINE_TESTS names the directory, from the environment or the
# command line, and defaults to the tests of the release WINE_RELEASE pins
# (WINE_TESTS_PINNED, below).
# The conformance runner takes explicit paths and knows no Wine layout, so
# this is the only place the layout is written down. One binary per leg, one
# runner process per binary, each leg named after its test binary: the i686
# leg runs the i386 binary against the i686 build, and the x86_64 leg the
# x86_64 binary, whose process the arm64 Wine runs as an ARM64EC one and which
# therefore loads the ARM64X build. The leg is also the label the runner
# records under (`--arch`).

# The tests every leg runs unless WINE_TESTS is given: the `lib/wine/tests` of
# the pinned release's tree (WINE_RELEASE_TREE), and under ISOLATED=1 a clone
# of them in the isolated root, since the layer writes its log beside a test
# binary and an isolated run writes into nothing another checkout reads. So a
# WINE_SDK ahead of the pin no longer changes what a conformance run compares.
# Every conformance target fetches the tree first (WINE_TESTS_FETCH) when
# WINE_TESTS is this default, and only then. CI names its SDK's own
# `lib/wine/tests`, the pinned release's, and downloads nothing twice.
WINE_TESTS_PINNED := $(if $(filter 1,$(ISOLATED)),$(ISOLATED_ROOT)/tests/$(WINE_RELEASE),$(if $(WINE_RELEASE_TREE),$(WINE_RELEASE_TREE)/lib/wine/tests))
WINE_TESTS ?= $(WINE_TESTS_PINNED)
WINE_TESTS_FETCH := $(if $(filter file,$(origin WINE_TESTS)),wine-tests)
D3D9_TEST_i686   := $(WINE_TESTS)/i386-windows/d3d9_test.exe
D3D9_TEST_x86_64 := $(WINE_TESTS)/x86_64-windows/d3d9_test.exe
# `d3d8.dll` is built for i686 alone, so only that leg runs `d3d8_test.exe`.
D3D8_TEST_i686   := $(WINE_TESTS)/i386-windows/d3d8_test.exe

# The Wine version the tests were built from, which the baseline's `# Wine:`
# header records and the runner holds it against (`--tests-wine-version`):
# never the version of the Wine that runs them, since WINE_TESTS may name the
# tests of another Wine than WINE_SDK. The first line of WINE_TESTS's
# `VERSION`, the file wine-build writes beside the tests from arm64-11.19-2
# on; else the `wine --version` of the Wine tree WINE_TESTS lies in, when that
# tree has a runnable `bin/wine`, as a WINE_TESTS naming WINE_SDK's own tests
# has; else empty, tests without either, which the runner reports as unknown.
# Expanded only by the conformance legs, after `wine-tests` has run. The runner
# is also told WINE_RELEASE (`--tests-release`), which it names when it refuses
# tests of another version than the baseline's header.
WINE_TESTS_TREE    = $(abspath $(WINE_TESTS)/../../..)
WINE_TESTS_VERSION = $(strip $(if $(wildcard $(WINE_TESTS)/VERSION),\
	$(shell head -n 1 '$(WINE_TESTS)/VERSION'),\
	$(shell [ -x '$(WINE_TESTS_TREE)/bin/wine' ] && '$(WINE_TESTS_TREE)/bin/wine' --version 2>/dev/null)))
tests_version_arg  = $(if $(1),--tests-wine-version '$(1)')

# Hard-fail on any warning (cargo counts emitted warnings, including ones
# replayed from cache, and errors at the end of the run) — applied only to the
# `check` legs so normal builds and a plain `cargo +$(RUST_STABLE) clippy` stay
# warning-tolerant. Unlike `-D warnings` (via clippy args or RUSTDOCFLAGS)
# this changes no compiler flags, so check runs share the build cache with
# plain invocations.
DENY_WARNINGS := --config 'build.warnings="deny"'

# The Wine trees `make install` and the legs install into: WINE_SDK, and the
# game tree WINE_INSTALL_DIR names when it is set, an arm64 Wine as well.
# Sorted, by absolute path, for its side effect of dropping a duplicate: under
# ISOLATED=1 both name the same clone, a WINE_INSTALL_DIR may name WINE_SDK
# itself, and the install loops must write each tree once.
INSTALL_DIRS := $(sort $(abspath $(WINE_SDK)) $(abspath $(WINE_INSTALL_DIR)))

# Both overridable, unlike the rest of these. The validation layer is on: it
# is here to catch Metal misuse on a real GPU. The Metal HUD is off: no test
# reads it, and it hooks every drawable present and reads the view's safe-area
# insets, an AppKit call, from the dispatch thread on which Metal runs the
# scheduled present. That read races AppKit's own work on the main thread and
# can abort a test process inside AppKit. MTL_HUD_ENABLED=1 on the command line
# or in the environment turns it back on to watch a run.
export MTL_HUD_ENABLED ?= 0
export MTL_DEBUG_LAYER ?= 1
# Apple's variable, read by the Main Thread Checker that the test config below
# loads into every test process (`debug.mainThreadChecker=true`): with it set,
# a report of an AppKit call off the main thread ends the process at the call,
# on the offending thread, so the runner charges the death to the test that
# made it instead of the report scrolling past in stderr. Inert for a process
# that does not load the checker, which is every game.
export MTC_CRASH_ON_REPORT ?= 1
export WINEDLLOVERRIDES = mscoree,mshtml=
export WINEDEBUG=+msync
export WINEMSYNC=1
# The suites, the benchmarks and clock-measure each pin their options through
# `MTLD3D_CONFIG`. An `MTLD3D_CONFIG_<KEY>` variable of the caller's shell would
# still set an option they do not pin, so none of these reaches a recipe.
ifneq ($(filter MTLD3D_CONFIG_%,$(.VARIABLES)),)
unexport $(filter MTLD3D_CONFIG_%,$(.VARIABLES))
endif
# A Wine with the `d3d8` family (Mach9 v0.7.0 and later) gives a 32-bit process
# Wine's d3d8 unless a rule sets `d3d8=mtld3d`, which a built-in rule does only
# from v0.9.0 on. The d3d8 end-to-end tests and conformance subtests are there
# to run mtld3d's, and WINE_SDK can name a Mach9 before v0.9.0, so every Wine
# this Makefile starts under a WINE_SDK with the family gets that rule; from
# v0.9.0 on it changes nothing. A Wine without the family gets none: it has no
# `d3d8` key. compatdb reads one rule per line and a later rule of the same
# kind wins, so a WINE_COMPATDB the caller set follows the rule and keeps the
# last word. A sub-make inherits the value with the rule already first and adds
# no second copy. The caller's value is read through `value` and stored simply
# expanded, in a sub-make too: a value from the environment or the command line
# is a recursive variable, so expanding it would turn a `$` in a rule
# (`env=FOO=$HOME`) into a make reference.
D3D8_TEST_RULE := exe=*;d3d8=mtld3d
define newline


endef
empty :=
space := $(empty) $(empty)
tab := $(shell printf '\t')
# The first line of $(1), whole, as one word. GNU Make 3.81 splits words on
# spaces and tabs but not on newlines (4.x splits on newlines too), so the
# blanks become `|` and then the newlines spaces, which works on both. The
# rule holds no `|`, so a first line with a blank in it, or a `|`,
# never equals the rule: `exe=*;d3d8=mtld3d dpi_aware=false` is not the rule.
first_line = $(firstword $(subst $(newline), ,$(subst $(tab),|,$(subst $(space),|,$(1)))))
ifneq ($(wildcard $(WINE_SDK)/lib/wine/d3d8),)
ifneq ($(call first_line,$(value WINE_COMPATDB)),$(D3D8_TEST_RULE))
override WINE_COMPATDB := $(D3D8_TEST_RULE)$(if $(value WINE_COMPATDB),$(newline)$(value WINE_COMPATDB))
else
override WINE_COMPATDB := $(value WINE_COMPATDB)
endif
export WINE_COMPATDB
endif

# Quiet locally, echoing under CI: a CI log is read after the fact by someone
# who cannot re-run the command, so the command line is the most useful thing
# in it. GitHub Actions (and every other runner) sets CI.
ifndef CI
MAKEFLAGS += --silent
endif

BUNDLE_NAME  := mtld3d.tar.xz
BUNDLE_OUT   := $(CURDIR)/windows/target/$(BUNDLE_NAME)
BUNDLE_STAGE := $(CURDIR)/windows/target/bundle

# Symbols for the same build, packed separately: nobody installing the layer
# needs them, but a crash report from a tester is unreadable without them. The
# `BUILD` file inside names the build, matching the identity every DLL logs on
# load, so an archive can be paired with a log without guessing.
DEBUG_NAME   := mtld3d-debug.tar.xz
DEBUG_OUT    := $(CURDIR)/windows/target/$(DEBUG_NAME)
DEBUG_STAGE  := $(CURDIR)/windows/target/bundle-debug

# The plugin for NotProton, packed out of the bundle's stage by
# scripts/bundle-notproton.sh: the same binaries in the folders NotProton
# takes them from, with the plugin files of `notproton/`.
NOTPROTON_OUT   := $(CURDIR)/windows/target/mtld3d-notproton.tar.xz
NOTPROTON_STAGE := $(CURDIR)/windows/target/bundle-notproton

# Target naming, two vocabularies with one rule each:
#
#   windows / unix   the two cargo workspaces, which are also the two
#                    directories. A leg split by workspace says which one it
#                    covers: `doc-unix`, `install-windows-i686`.
#   pe / host        the target family: a PE cross-compile versus this machine's
#                    own arch. A leg split by target says which one it takes:
#                    `clippy-pe-i686`, `clippy-host`. The clippy legs are named
#                    this way because the target is what actually splits them
#                    (see the comment there), and the host leg spans a crate
#                    from each workspace, so no workspace name would fit it.
#
# The arch suffix of a build, install or lint leaf is the target's own
# spelling, i686 / arm64x for PE and arm64 for the unix `.so`, matching the
# OUT_* variables above. A test leg (`test-e2e-*`, `conformance-*`) is named
# after its test binary instead: i686, x86_64 or arm64. A `-perf`
# suffix runs the legs it names again on a PERF=1 build: `clippy-perf`,
# `test-unit-perf`. A `-native-d3d` suffix names a leg of the native build,
# `d3d9` and the unix side linked into one dylib for this machine's arch:
# `clippy-native-d3d`, `doc-native-d3d`, `test-e2e-native-d3d`,
# `bundle-native-d3d`.
#
# Every target here is phony: the recipes write into cargo's target dirs and the
# Wine install, never into a file named after the target.
.PHONY: all windows windows-i686 windows-arm64x unix unix-arm64 \
	install install-windows-i686 install-windows-arm64x install-unix-arm64 \
	bundle production-assert-gate stage stage-build stage-tests \
	clean-isolated clean-isolated-orphans \
	configure-test-prefix configure-test-prefix-locked configure-test-prefix-session \
	configure-test-prefix-boot \
	hybrid-winebuild-check test test-unit test-unit-random test-unit-faults \
	test-e2e-i686 test-e2e-x86_64 test-e2e-arm64 \
	test-e2e-native-d3d \
	bench bench-ab bench-compare bench-shape clean-bench-ab bench-host bench-host-build \
	clock-measure clock-measure-ab clock-measure-report test-clock-measure test-notproton \
	cache-inventory \
	conformance conformance-i686 conformance-x86_64 \
	conformance-baseline conformance-baseline-i686 conformance-baseline-x86_64 \
	conformance-scale conformance-scale-i686 conformance-scale-x86_64 \
	conformance-baseline-scale-i686 conformance-baseline-scale-x86_64 \
	conformance-isolate wine-tests fmt fmt-check clippy clippy-pe-i686 clippy-pe-arm64x \
	clippy-host clippy-native-d3d native-d3d bundle-native-d3d clippy-perf test-unit-perf audit test-isolation test-e2e-discovery doc doc-windows doc-unix doc-native-d3d check clean upgrade \
	upgrade-incompat setup setup-rust setup-nextest setup-dev setup-wine fetch e2e-example

all: windows unix

windows: windows-i686 windows-arm64x
unix: unix-arm64

# Per-arch build leaves. Each PE arch and each unix arch is independent, so a
# job (or a developer) that only needs one does not pay for the others; the
# aggregates above keep the everything-at-once habit.
#
# mtld3d.dll is only ever a Wine builtin (it owns the unix-call globals), so it
# gets the builtin signature at build time. d3d9.dll stays an ordinary native PE
# here: `install` and `bundle` mark their staged copies instead, so the build
# output can also be loaded as a native override in Wine distributions we don't
# control (CrossOver).
#
# The "fake DLL" placeholder is a prefix marker for the mtld3d builtin name,
# since Wine resolves a builtin by finding a marker for that NAME in the
# prefix's system directories before it loads the real module out of lib/wine.
# `install` does not need one and does not ship one: wineboot stamps a marker
# for every builtin it finds in lib/wine when it creates a prefix, and the
# install targets run first. Only `bundle` carries it, under prefix-markers/
# rather than wine/, for the case where that ordering does not hold: an
# existing prefix, or a Wine installation we do not control. The ARM64X build
# gets a hybrid one (`windows-arm64x`), which native ARM64 and x64 processes
# both accept.
#
# The i686 DLLs are linked here the way the ARM64X ones are, each crate built
# as a static library and linked against llvm-mingw's CRT in LLD's MinGW mode
# (`windows-arm64x` below says what that takes). rustc cannot link them
# itself: it names the exports of an i386 DLL by their decorated symbols
# (`_DllMain@12`), which the MinGW mode decorates once more, so they would
# name nothing. Here the `.def` names them, as for the ARM64X link, and the
# link finds each stdcall entry under its decorated symbol. The libraries
# after the CRT are what d3d9, snmalloc and std import, in the order rustc's
# link named them, so that a function more than one of them defines
# (`AllocateLocallyUniqueId` in `advapi32` and `mincore`) is imported from the
# DLL it was before. Wine's `ntdll` goes last as in the ARM64X link; on i386
# it also carries the 64-bit arithmetic of MSVC's static CRT that the Rust
# code calls (`_aulldiv`). The compiler runtime of llvm-mingw's clang carries
# `_alloca`, the stack probe the CRT calls and `_chkstk` jumps to
# (`unix/shared/src/msvc_crt.rs`). `/largeaddressaware` gives a
# 32-bit game the 4 GB of address space a 64-bit Windows or Wine gives such a
# process, as rustc's link did, and `/pdbaltpath` keeps the build machine's
# path out of the image, as rustc's did. The image has no table of safe
# exception handlers (`/safeseh`), which llvm-mingw's CRT is not built for.
I686_CRT      := $(LLVM_MINGW)/i686-w64-mingw32/lib
I686_SYSLIBS  := mingw32 mingwex ucrt gdi32 advapi32 user32 kernel32 mincore ws2_32 \
	userenv bcrypt dbghelp synchronization

# $(1) = crate and DLL name, $(2) = its `.def` under `windows/`, $(3) = its
# version resource (D3D_VERSION_RES), if it has one. The compiler runtime's
# path is asked of the install's clang when the link runs, after
# LLVM_MINGW_REQUIRE has checked the install.
#
# Both PE links pass `/Brepro`, so linking the same objects again gives the
# same bytes: LLD writes a hash of the image where the COFF header and the
# debug directory would carry the link time. Nothing reads the field as a
# time: the image identity each DLL logs is its PDB GUID
# (`unix/shared/src/identity.rs`), and Wine's loader compares it only as a
# first filter before it checks that two mappings are the same file.
define i686_link
lld-link -lldmingw /dll /machine:x86 /nodefaultlib /opt:ref,icf /largeaddressaware /Brepro \
	/entry:DllMainCRTStartup /def:windows/$(2) \
	/debug /pdb:$(OUT_i386)/$(1).pdb /pdbaltpath:%_PDB% /out:$(OUT_i386)/$(1).dll \
	$(I686_CRT)/dllcrt2.o $(OUT_i386)/$(1).lib $(3) \
	$(foreach lib,$(I686_SYSLIBS),$(I686_CRT)/lib$(lib).a) \
	"$$('$(LLVM_MINGW)/bin/clang' --target=i686-w64-mingw32 -print-libgcc-file-name)" \
	$(WINE_SDK)/lib/wine/i386-windows/libntdll.a
endef

windows-i686:
	$(WINE_SDK_REQUIRE)
	$(LLVM_MINGW_REQUIRE)
	cd windows && for crate in mtld3d d3d9 d3d8; do \
		cargo +$(RUST_STABLE) rustc --profile $(PROFILE) --target $(PE_i386) \
			-p $$crate --crate-type staticlib $(FRAME_POINTERS) || exit ; \
	done
	$(call SNMALLOC_CHECK_ARCHIVES,$(OUT_i386)/d3d9.lib)
	$(call i686_link,mtld3d,shim/mtld3d.def)
	$(call D3D_VERSION_RES,d3d9,$(OUT_i386)/d3d9.res)
	$(call i686_link,d3d9,d3d9/d3d9.def,$(OUT_i386)/d3d9.res)
	$(call EXPORT_ORDINAL_GATE,$(OUT_i386)/d3d9.dll)
	$(call D3D_VERSION_GATE,$(OUT_i386)/d3d9.dll)
	$(call D3D_VERSION_RES,d3d8,$(OUT_i386)/d3d8.res)
	$(call i686_link,d3d8,d3d8/d3d8.def,$(OUT_i386)/d3d8.res)
	$(call EXPORT_ORDINAL_GATE,$(OUT_i386)/d3d8.dll,windows/d3d8/d3d8.def)
	$(call D3D_VERSION_GATE,$(OUT_i386)/d3d8.dll)
	$(WINEBUILD) --builtin $(OUT_i386)/mtld3d.dll
	$(WINEBUILD) --fake-module -o $(OUT_i386)/mtld3d.fake.dll -b i686-windows --dll $(OUT_i386)/mtld3d.dll

# ARM64X `d3d9.dll` and `mtld3d.dll`: the layout an arm64 Wine keeps its own
# builtins in, one image under `lib/wine/aarch64-windows` holding an ARM64 half
# for arm64 processes and an ARM64EC half that x64 processes run natively.
# 32-bit processes still load the i386 DLLs. Rust has no ARM64X target, so
# each crate is built once per half as a static library, and one
# `lld-link /machine:arm64x` puts both halves into one image.
#
# The CRT is llvm-mingw's, as for every PE image. `dllcrt2.o` is the DLL entry
# point: it runs the static initializers std registers, sets up TLS and runs
# the module's atexit table at detach. `-lldmingw` is the linker mode that CRT
# is written for, in which LLD supplies the constructor list `libmingw32.a`
# reads. `kernel32` precedes `mincore`, so what both define is imported from
# `KERNEL32.dll` as the x86 DLLs import it, and only what `kernel32` lacks
# (`WaitOnAddress`, `VirtualAlloc2FromApp`) comes from the API sets. `ntdll` is
# Wine's own import library rather than llvm-mingw's, the one the `unix_lib.o`
# inside the shim is built against, and it carries the ARM64EC stack probe. It
# goes last: LLD takes a symbol from the first library that defines it, and
# Wine's ntdll also exports C runtime functions (`memcpy`, `_errno`) that have
# to come from the ucrt the rest of the CRT uses. From release 20260826 on,
# llvm-mingw keeps both halves in its `aarch64-w64-mingw32` sysroot:
# `dllcrt2.o` and every archive member there is a hybrid object carrying an
# ARM64 and an ARM64EC object, so each is named once, by path, and serves both
# halves. An older release keeps ARM64EC in an `arm64ec-w64-mingw32` sysroot of
# its own, which this link does not read, so the check below asks for the
# hybrid `dllcrt2.o` and names the release that brings it. `/defarm64native`
# exports the same names from the ARM64 half as `/def` does from the EC half.
# `/opt:ref,icf` is what rustc passes for the x86 DLLs, and `/debug` would
# otherwise turn both off: it drops the code nothing reaches, along with any C
# assertion import that code carries.
#
# The linker has to be LLD 23 or newer. An ARM64X image has one TLS directory
# field, and each half brings its own `_tls_used`, `_tls_index` and TLS
# callbacks; LLD 23 gives the EC view its own directory through an ARM64X
# relocation, where LLD 22 hands both views the ARM64 one, so an x64 process
# runs the ARM64 TLS callbacks under the x64 emulator and its EC code reads a
# TLS index the loader never set. llvm-mingw ships its own `lld-link`, LLD
# 23.1.6 in release 20261117, which CI links with; Homebrew's `lld` is another
# one. An llvm-mingw release older than that may carry an older LLD, so the
# version is checked here rather than implied by LLVM_MINGW_MIN.
#
# LLVM_MINGW is the CRT, its `llvm-readobj` tells a hybrid object from a plain
# one and its `llvm-nm` reads the static libraries for the checks below;
# ARM64X_LLD is the linker; WINE_SDK holds the Wine archives (all three at the
# top of this file).
ARM64X_LLD_MIN     := 23
ARM64X_CRT         := $(LLVM_MINGW)/aarch64-w64-mingw32/lib
ARM64X_SYSLIBS     := mingw32 mingwex ucrt kernel32 mincore user32 advapi32 gdi32 ws2_32 \
	userenv bcrypt dbghelp

# What every PE build, lint and documentation leg needs of LLVM_MINGW, checked
# before it builds so that a missing piece is named instead of surfacing as a
# build-script or link error: an llvm-mingw install of release 20260826 or
# newer, whose aarch64 sysroot carries the hybrid objects the ARM64X link
# takes, with the startup objects of every sysroot a PE image links from, the
# compilers of the C and C++ of build scripts, the two tools the checks below
# run, and the resource compiler of D3D_VERSION_RES, whose preprocessor is that
# clang. One shell line that exits 2 with a message on the first thing
# missing.
LLVM_MINGW_MIN := 20260826
define LLVM_MINGW_REQUIRE
[ -n '$(LLVM_MINGW)' ] || { echo "LLVM_MINGW is not set; it names the llvm-mingw install ($(LLVM_MINGW_MIN) or newer) whose CRT, import libraries and headers every PE build takes" >&2; exit 2; }; \
for file in bin/llvm-nm bin/llvm-readobj bin/llvm-rc bin/clang bin/clang++ \
	i686-w64-mingw32/lib/dllcrt2.o x86_64-w64-mingw32/lib/crt2.o aarch64-w64-mingw32/lib/dllcrt2.o; do \
	[ -e '$(LLVM_MINGW)/'$$file ] || { echo "LLVM_MINGW=$(LLVM_MINGW) has no $$file; it names an llvm-mingw install, $(LLVM_MINGW_MIN) or newer" >&2; exit 2; }; \
done; \
'$(LLVM_MINGW)/bin/llvm-readobj' --file-headers '$(ARM64X_CRT)/dllcrt2.o' 2>/dev/null | grep -q IMAGE_FILE_MACHINE_ARM64EC || { echo "LLVM_MINGW=$(LLVM_MINGW) has an aarch64-w64-mingw32/lib/dllcrt2.o with no ARM64EC half; the ARM64X link needs llvm-mingw $(LLVM_MINGW_MIN) or newer, whose aarch64 sysroot carries hybrid objects" >&2; exit 2; }
endef

# What the leg needs beyond the i686 leg's toolchain and WINE_SDK_REQUIRE,
# checked before it builds so that a missing piece is named instead of
# surfacing as a build-script or link error. ARM64X_REQUIRE_TARGETS is what
# cargo needs for the two halves beyond the Wine archives: both Rust targets,
# and the targets $(1) adds, the x64 one where a recipe builds or lints the
# x64 test binaries the x86_64 legs run. ARM64X_REQUIRE_LINK is the linker the
# link adds. Each is one shell line that exits 2 with a message on the first
# thing missing.
define ARM64X_REQUIRE_TARGETS
installed=$$(rustup target list --installed --toolchain $(RUST_STABLE) 2>/dev/null); \
for target in $(PE_arm64) $(PE_arm64ec) $(1); do \
	echo "$$installed" | grep -qx $$target || { echo "ARM64X: the Rust target $$target is not installed for $(RUST_STABLE); \`make setup-rust\` adds it" >&2; exit 2; }; \
done
endef
define ARM64X_REQUIRE_LINK
[ -n '$(ARM64X_LLD)' ] || { echo "ARM64X: ARM64X_LLD is not set; it names an lld-link $(ARM64X_LLD_MIN) or newer, such as \$$LLVM_MINGW/bin/lld-link of llvm-mingw 20261117 or Homebrew's (\`brew install lld\`)" >&2; exit 2; }; \
version=$$('$(ARM64X_LLD)' --version 2>/dev/null | sed -n 's/.*LLD \([0-9][0-9]*\)\..*/\1/p'); \
[ -n "$$version" ] || { echo "ARM64X: ARM64X_LLD=$(ARM64X_LLD) is no LLD; it names an lld-link $(ARM64X_LLD_MIN) or newer, such as \$$LLVM_MINGW/bin/lld-link of llvm-mingw 20261117 or Homebrew's (\`brew install lld\`)" >&2; exit 2; }; \
[ "$$version" -ge $(ARM64X_LLD_MIN) ] || { echo "ARM64X: ARM64X_LLD=$(ARM64X_LLD) is LLD $$version, and the ARM64X link needs $(ARM64X_LLD_MIN) or newer" >&2; exit 2; }
endef

# `-fno-threadsafe-statics` (see `windows/.cargo/config.toml`) is sound only
# while every guarded local static in the C++ is one that a lock of its own
# already serializes, which for this snmalloc version is one, the handler
# latch in `PALWindows::initialise_for_singleton` under its `Singleton`. So the
# guard variables the static libraries of `d3d9.dll` carry, $(1), are held to
# exactly that one, and a thread-safe guard (`__cxa_guard_acquire`) would mean
# the flag stopped applying. The same pass checks that snmalloc's thread-exit
# teardown is the one `windows/d3d9/src/platform/win32/thread_exit.rs` calls,
# `_malloc_thread_cleanup`, and that nothing registers a `thread_local`
# destructor (`__cxa_thread_atexit`) for the CRT to run beside it. An snmalloc
# upgrade that trips either has to be read before the list moves. The C++ is
# compiled for llvm-mingw's target, so the names are Itanium's, read without
# the prefix an i386 or ARM64EC symbol carries; the guarded static's argument
# is a `size_t`, `j` on i386 and `y` on the 64-bit halves.
SNMALLOC_STATIC_GUARD := _ZGVZN8snmalloc10PALWindows24initialise_for_singletonEP[jy]E4tidy
define SNMALLOC_CHECK_ARCHIVES
for lib in $(1); do \
	symbols=$$($(LLVM_MINGW)/bin/llvm-nm $$lib 2>/dev/null) || { echo "llvm-nm cannot read $$lib" >&2; exit 1; }; \
	guards=$$(echo "$$symbols" | awk '{ print $$NF }' | LC_ALL=C sed -E 's/^#?_?(_ZGV)/\1/' | grep -E '^_ZGV|__cxa_guard_' | sort -u); \
	echo "$$guards" | grep -qxE '$(SNMALLOC_STATIC_GUARD)' && [ "$$(echo "$$guards" | wc -l)" -eq 1 ] || { echo "$$lib carries the static guards [$$guards] where the C++ built with -fno-threadsafe-statics may only carry the one matching [$(SNMALLOC_STATIC_GUARD)]" >&2; exit 1; }; \
	echo "$$symbols" | grep -qE ' T #?_?_malloc_thread_cleanup$$' || { echo "$$lib defines no _malloc_thread_cleanup, so no thread exit would tear its allocator down" >&2; exit 1; }; \
	! echo "$$symbols" | grep -qE ' #?_?_(_cxa_thread_atexit|_tlregdtor)$$' || { echo "$$lib registers a thread_local destructor, which the CRT would run beside the TLS callback that tears the allocator down" >&2; exit 1; }; \
done
endef

# $(1) = crate and DLL name, $(2) = its `.def` under `windows/`, $(3) = its
# version resource, if it has one, which both views of the image share.
# `/Brepro` as for the i686 link (see `i686_link`).
define arm64x_link
$(ARM64X_LLD) -lldmingw /dll /machine:arm64x /nodefaultlib /opt:ref,icf /Brepro \
	/entry:DllMainCRTStartup /def:windows/$(2) /defarm64native:windows/$(2) \
	/debug /pdb:$(OUT_arm64x)/$(1).pdb /out:$(OUT_arm64x)/$(1).dll \
	$(ARM64X_CRT)/dllcrt2.o $(OUT_arm64)/$(1).lib $(OUT_arm64ec)/$(1).lib $(3) \
	$(foreach lib,$(ARM64X_SYSLIBS),$(ARM64X_CRT)/lib$(lib).a) \
	$(WINE_SDK)/lib/wine/aarch64-windows/libntdll.a
endef

windows-arm64x:
	$(WINE_SDK_REQUIRE)
	$(call ARM64X_REQUIRE_TARGETS)
	$(LLVM_MINGW_REQUIRE)
	$(ARM64X_REQUIRE_LINK)
	cd windows && for target in $(PE_arm64) $(PE_arm64ec); do \
		for crate in mtld3d d3d9; do \
			cargo +$(RUST_STABLE) rustc --profile $(PROFILE) --target $$target \
				-p $$crate --crate-type staticlib $(FRAME_POINTERS) || exit ; \
		done ; \
	done
	$(call SNMALLOC_CHECK_ARCHIVES,$(OUT_arm64)/d3d9.lib $(OUT_arm64ec)/d3d9.lib)
	mkdir -p $(OUT_arm64x)
	$(call arm64x_link,mtld3d,shim/mtld3d.def)
	$(call D3D_VERSION_RES,d3d9,$(OUT_arm64x)/d3d9.res)
	$(call arm64x_link,d3d9,d3d9/d3d9.def,$(OUT_arm64x)/d3d9.res)
	$(call EXPORT_ORDINAL_GATE,$(OUT_arm64x)/d3d9.dll)
	$(call D3D_VERSION_GATE,$(OUT_arm64x)/d3d9.dll)
	$(WINEBUILD) --builtin $(OUT_arm64x)/mtld3d.dll
	$(WINEBUILD) --fake-module -o $(OUT_arm64x)/mtld3d.fake.dll -b aarch64-windows -marm64x --dll $(OUT_arm64x)/mtld3d.dll
	$(call HYBRID_PLACEHOLDER_CHECK,$(OUT_arm64x)/mtld3d.fake.dll)

# On Mach-O the DWARF stays behind in the compiler's `.o` files, with only a
# debug map in the dylib pointing at them by absolute path; `dsymutil` walks
# that map and gathers the DWARF into a `.dSYM`, the shippable equivalent of
# an MSVC `.pdb`. Run it on a copy already named `mtld3d.so`, because it
# stamps the inner DWARF file after the input's basename and lldb looks it up
# by that name — renaming the bundle afterwards produces one lldb won't find.
unix-arm64:
	cd unix && cargo +$(RUST_STABLE) rustc --profile $(PROFILE) --target $(UNIX_TARGET_arm64) \
		-p mtld3d-unix --crate-type cdylib $(FRAME_POINTERS) -- -C link-arg=-Wl,-install_name,@rpath/mtld3d.so
	cp -c $(OUT_unix_arm64)/libmtld3d_unix.dylib $(OUT_unix_arm64)/mtld3d.so
	rm -rf $(OUT_unix_arm64)/mtld3d.so.dSYM
	dsymutil $(OUT_unix_arm64)/mtld3d.so

# `make install` installs into every tree INSTALL_DIRS names, each an arm64
# Wine, the i686 build, the ARM64X build and the arm64 `mtld3d.so`.
install: install-windows-i686 install-windows-arm64x install-unix-arm64

# Per-arch install leaves, named after the build leaf each one installs: a test
# leg installs the one PE build it exercises plus the unix `.so`, and only
# `install` (and `bundle`) covers everything.
#
# Each leaf first checks that a tree is an arm64 Wine with the mtld3d subtree
# (WINE_ARM64_CHECK), and fails on any other, an x86_64 Wine included. It
# installs only into directories the Wine already has; a missing one fails the
# install, which never creates an arch directory. The i686 leaf installs into
# `i386-windows`, the ARM64X leaf into `aarch64-windows`, from where an arm64
# Wine loads the builtins of an x64 program, which runs as an ARM64EC process,
# and `install-unix-arm64` into `aarch64-unix`.
#
# The Wine keeps every Direct3D implementation in its own subtree and its
# compatdb.so picks one per process: `lib/wine/d3d9/mtld3d/<arch>` is
# prepended to the builtin search and the default dirs carry only fake-module
# markers (winebuild `--fake-module`, the placeholder wineboot stamps into the
# prefix so the prepended tree's DLL loads). `MTLD3D_TREE` names the subtree of
# a given root, and each leaf writes into it, re-stamping the markers so a
# root whose markers an earlier install overwrote is whole again.
# The placeholder's machine decides which module the loader accepts. In
# `aarch64-windows` it follows the rule wine-build's bundle stamps its own
# markers by (`hybrid_marker` in its bundle-wine.sh): a hybrid one
# (`-marm64x`, an ARM64 placeholder with ARM64EC metadata) when every tree of
# the family that has the DLL holds an ARM64 image of it, as the ARM64X build
# and Wine's own ARM64X builtins are, and AMD64 otherwise, as when another
# tree of the family holds an x86_64 build of it. An x64 process, which runs
# as ARM64EC, accepts both and
# loads the module's x64 view behind an AMD64 one; behind a hybrid one the
# view follows the main program, so a native ARM64 program can load the name
# too (compatdb gives it Wine's own d3d9), where an AMD64 placeholder fails its
# load with ERROR_BAD_EXE_FORMAT. A plain ARM64 placeholder, without that
# metadata, would fail an x64 process's load the same way. The rule reads the
# PE machine (PE_MACHINE) and not the load config, so a plain ARM64 image
# counts as ARM64X; neither kind of marker lets an x64 process load such an
# image, and a wine-build Wine holds none. A hybrid marker also takes a
# winebuild that writes that metadata into it, which wine-build's is from
# arm64-11.19-2 on; with an older one the install fails
# (HYBRID_PLACEHOLDER_CHECK).
#
# The d3d9.dll copies under lib/wine get the builtin signature in place: the
# loader ignores unsigned PEs on the builtin search path. Symbols travel with
# each binary, the `.pdb` beside every PE and the `.dSYM` beside the `.so`, so a
# local crash symbolicates against the installed files with no extra flags.
MTLD3D_TREE = $(1)/lib/wine/d3d9/mtld3d

# The tree of mtld3d's `d3d8.dll` in a Wine whose compatdb has the `d3d8`
# family, Mach9 v0.7.0 and later: its own `lib/wine/d3d8`, with a tree per
# implementation that holds `i386-windows` alone, since neither has a 64-bit
# `d3d8.dll`. compatdb prepends it after the d3d9 tree, so it is searched
# first, and gives it to an i386 process only under a rule that sets
# `d3d8=mtld3d` beside `d3d9=mtld3d`; without one the process keeps Wine's
# d3d8. From v0.9.0 on a built-in rule sets it for every process; before that
# D3D8_TEST_RULE does for the tests. PE_PAIR_INSTALL says what goes where.
D3D8_TREE = $(1)/lib/wine/d3d8/mtld3d

# A field of the PE image $(1), in hex: the $(4) bytes at $(2) past the start
# of its PE header, read as od's type $(3). The PE header starts at the offset
# stored at 0x3c, with its four-byte `PE\0\0` signature; od reads in the host's
# byte order, little-endian as the PE's is. od rather than llvm-readobj,
# because an install from a stage runs on a machine with no toolchain. It
# exits 1 when the file has no signature where its offset points or ends before
# the field, and so runs only in a command substitution, whose status the
# caller checks.
define PE_FIELD
off=$$(od -An -tu4 -j60 -N4 "$(1)" | tr -d ' ') ; \
[ -n "$$off" ] && [ "$$(od -An -tx1 -j$$off -N4 "$(1)" | tr -d ' ')" = 50450000 ] || exit 1 ; \
field=$$(od -An -t$(3) -j$$(( off + $(2) )) -N$(4) "$(1)" | tr -d ' ') ; \
[ $${#field} = $$(( $(4) * 2 )) ] || exit 1 ; echo $$field
endef

# The COFF machine of the PE image $(1), as four hex digits: 8664 for AMD64,
# 014c for i386, aa64 for ARM64, which an ARM64X image says too.
PE_MACHINE = $(call PE_FIELD,$(1),4,x2,2)

# The load-config entry of the data directory of the PE32+ image $(1), its RVA
# and size as sixteen hex digits, all zero when the image has none: the entry
# is the eleventh of the optional header's directories, 216 bytes past the PE
# signature. The optional header's magic, 24 bytes past it, has to say PE32+
# (0x20b), whose directories sit there; anything else exits 1 as PE_FIELD does.
define PE_LOAD_CONFIG
[ "$$($(call PE_FIELD,$(1),24,x2,2))" = 020b ] || exit 1 ; \
$(call PE_FIELD,$(1),216,x4,8)
endef

# Sets `target` to the hybrid marker's winebuild target when the marker for
# `$$dll` in the Wine directory $(1) is to be hybrid (the rule above): $(1) is
# `aarch64-windows` and every tree beside `$$tree` in its family directory
# that has the DLL holds an ARM64 image of it, `$$tree` itself counted by the
# DLL about to be installed there, from the build directory $(2). A DLL whose
# machine PE_MACHINE cannot read fails the install naming it, as the bundle's
# rule does, rather than count as not ARM64 and cut native ARM64 processes
# off the name; the failure removes PE_PAIR_INSTALL's scratch `$$stamped`.
define HYBRID_MARKER_RULE
if [ "$(1)" = aarch64-windows ]; then \
	hybrid=1 ; \
	for impl in "$${tree%/*}"/*/; do \
		f="$${impl}$(1)/$$dll.dll" ; \
		[ "$$impl" != "$$tree/" ] || f="$(2)/$$dll.dll" ; \
		[ -f "$$f" ] || continue ; \
		machine=$$($(call PE_MACHINE,$$f)) || { echo "$$f is no PE image whose machine make install can read, so the marker of $$dll.dll cannot follow the rule that keeps it loadable for native ARM64 processes; replace or remove the file" >&2 ; rm -rf "$$stamped" ; exit 2 ; } ; \
		[ "$$machine" = aa64 ] || hybrid= ; \
	done ; \
	[ -z "$$hybrid" ] || target="aarch64-windows -marm64x" ; \
fi
endef

# Fails unless $(1), a placeholder WINEBUILD just wrote with `-marm64x`, is a
# hybrid one. A winebuild that predates hybrid placeholders, such as the one of
# wine-build's arm64-11.19-1, accepts `-marm64x` but writes a plain ARM64
# placeholder with no load config, which an x64 process refuses
# (STATUS_INVALID_IMAGE_FORMAT), so every x64 program would lose the name. A
# load config that is there stands for the ARM64EC metadata: the known
# winebuilds write either none at all or a full one whose CHPE pointer names
# that metadata. An unreadable placeholder, or one that is no PE32+ image,
# fails too. $(2), optional, are commands run before a failure exits, such as
# the removal of a scratch directory. The install, `windows-arm64x` and
# HYBRID_WINEBUILD_CHECK run it.
define HYBRID_PLACEHOLDER_CHECK
config=$$($(call PE_LOAD_CONFIG,$(1))) || { echo "$(1), the placeholder $(WINEBUILD) just wrote, is no PE32+ image whose load config make can read" >&2 ; $(2) exit 2 ; } ; \
[ "$$config" != 0000000000000000 ] || { echo "$(WINEBUILD) is too old: it writes a -marm64x placeholder without the ARM64EC metadata of a hybrid one, which an x64 process refuses ($(1)); WINE_SDK has to be wine-build arm64-11.19-2 or later" >&2 ; $(2) exit 2 ; }
endef

# Fails unless WINEBUILD writes hybrid placeholders, before an install leaf
# touches any Wine: the leaves run one after another, so
# the ARM64X one finding out last would leave the i686 pair and the unix
# library already replaced. It stamps a scratch placeholder from one of
# WINE_SDK's own ARM64X builtins and holds it to HYBRID_PLACEHOLDER_CHECK.
HYBRID_PROBE_DLL := $(WINE_SDK)/lib/wine/aarch64-windows/kernel32.dll
define HYBRID_WINEBUILD_CHECK
probe=$$(mktemp -d "$${TMPDIR:-/tmp}/mtld3d-probe.XXXXXX") || exit ; \
$(WINEBUILD) --fake-module -o "$$probe/probe.dll" -b aarch64-windows -marm64x --dll '$(HYBRID_PROBE_DLL)' || { rm -rf "$$probe" ; exit 1 ; } ; \
$(call HYBRID_PLACEHOLDER_CHECK,$$probe/probe.dll,rm -rf "$$probe" ;) ; \
rm -rf "$$probe"
endef

# $(1) = the Wine root, $(2) = the build directory of the pair, $(3) = the
# Wine directory it goes into, $(4) = the winebuild target of its markers,
# which HYBRID_MARKER_RULE replaces with the hybrid one where it applies; a
# hybrid one is held to HYBRID_PLACEHOLDER_CHECK.
# Installs `d3d9.dll` and `mtld3d.dll` with their `.pdb`s, and in
# `i386-windows` `d3d8.dll`, which is built for i686 alone, by whether the
# Wine has D3D8_TREE's `i386-windows`:
#  - With it, `d3d8.dll` goes there, builtin-signed, and its i386 marker in
#    the default directory is stamped from it on every install, as the d3d9
#    pair's are. The Mach9 bundle stamps that marker by the same rule: from
#    the first tree of its D3D8_IMPLS that has the DLL, mtld3d.
#  - Without it (no `d3d8` family, or one built without the mtld3d tree),
#    `d3d8.dll` is left out with a line saying why, and the d3d8 tests then
#    fail naming it. It never goes into the d3d9 tree: a Mach9 whose compatdb
#    sends d3d9 to mtld3d searches that tree for d3d8 too, so one there would
#    switch every 32-bit D3D8 game from Wine's d3d8.
# Either way a `d3d8.dll` an earlier install left in the d3d9 tree goes. The
# markers are
# stamped into a scratch directory and checked there before anything in the
# Wine changes, so a winebuild that cannot write them fails the install with
# the Wine's pair and placeholders as they were: overwriting a working AMD64
# placeholder with a plain ARM64 one would cut every x64 program off the name.
define PE_PAIR_INSTALL
tree="$(call MTLD3D_TREE,$(1))" ; \
[ -d "$$tree/$(3)" ] || { echo "$$tree/$(3) does not exist; make install writes only into the arch directories a Wine already has" >&2 ; exit 2 ; } ; \
[ -d "$(1)/lib/wine/$(3)" ] || { echo "$(1)/lib/wine/$(3) does not exist; make install writes only into the arch directories a Wine already has" >&2 ; exit 2 ; } ; \
$(if $(filter i386-windows,$(3)),d3d8tree="$(call D3D8_TREE,$(1))/$(3)" ;) \
stamped=$$(mktemp -d "$${TMPDIR:-/tmp}/mtld3d-markers.XXXXXX") || exit ; \
for dll in d3d9 mtld3d; do \
	target=$(4) ; \
	$(if $(filter i386-windows,$(3)),,$(call HYBRID_MARKER_RULE,$(3),$(2)) ;) \
	$(WINEBUILD) --fake-module -o "$$stamped/$$dll.dll" -b $$target --dll "$(2)/$$dll.dll" || { rm -rf "$$stamped" ; exit 1 ; } ; \
	$(if $(filter i386-windows,$(3)),,if [ "$$target" != "$(4)" ]; then $(call HYBRID_PLACEHOLDER_CHECK,$$stamped/$$dll.dll,rm -rf "$$stamped" ;) ; fi ;) \
done ; \
$(if $(filter i386-windows,$(3)),[ ! -d "$$d3d8tree" ] || $(WINEBUILD) --fake-module -o "$$stamped/d3d8.dll" -b $(4) --dll "$(2)/d3d8.dll" || { rm -rf "$$stamped" ; exit 1 ; } ;) \
cp -c $(2)/mtld3d.dll $(2)/mtld3d.pdb $(2)/d3d9.dll $(2)/d3d9.pdb "$$tree/$(3)/" || { rm -rf "$$stamped" ; exit 1 ; } ; \
$(WINEBUILD) --builtin "$$tree/$(3)/d3d9.dll" || { rm -rf "$$stamped" ; exit 1 ; } ; \
$(if $(filter i386-windows,$(3)),rm -f "$$tree/$(3)/d3d8.dll" "$$tree/$(3)/d3d8.pdb" ; \
if [ -d "$$d3d8tree" ]; then { cp -c $(2)/d3d8.dll $(2)/d3d8.pdb "$$d3d8tree/" && $(WINEBUILD) --builtin "$$d3d8tree/d3d8.dll" ; } || { rm -rf "$$stamped" ; exit 1 ; } ; \
elif [ -d "$(1)/lib/wine/d3d8" ]; then echo "$(1) gets no d3d8.dll: its d3d8 family has no mtld3d tree ($$d3d8tree)" ; \
else echo "$(1) gets no d3d8.dll: it has no lib/wine/d3d8 (the d3d8 family of Mach9 v0.7.0 and later) and in its d3d9 tree d3d8.dll would switch every 32-bit D3D8 game from Wine's d3d8" ; fi ;) \
rm -f "$(1)/lib/wine/$(3)/d3d9.pdb" "$(1)/lib/wine/$(3)/mtld3d.pdb" ; \
mv -f "$$stamped"/*.dll "$(1)/lib/wine/$(3)/" || { rm -rf "$$stamped" ; exit 1 ; } ; \
rmdir "$$stamped"
endef

# $(1) = the Wine root, $(2) = the build directory of the `.so`, $(3) = the
# Wine unix directory it goes into. The default unix dir carries no mtld3d.so
# at all, so one an earlier install left there goes.
define UNIX_INSTALL
tree="$(call MTLD3D_TREE,$(1))" ; \
[ -d "$$tree/$(3)" ] || { echo "$$tree/$(3) does not exist; make install writes only into the arch directories a Wine already has" >&2 ; exit 2 ; } ; \
cp -c $(2)/mtld3d.so "$$tree/$(3)/" || exit ; \
rm -rf "$$tree/$(3)/mtld3d.so.dSYM" ; \
$(call clone_tree,$(2)/mtld3d.so.dSYM,"$$tree/$(3)/mtld3d.so.dSYM") || exit ; \
rm -rf "$(1)/lib/wine/$(3)/mtld3d.so" "$(1)/lib/wine/$(3)/mtld3d.so.dSYM"
endef

# The check behind the NDEBUG wiring at the top of this file: a production
# binary carries no C or C++ assertion path. An `assert` compiled without NDEBUG
# leaves an import of the C library's handler, `__assert_rtn` in a Mach-O image
# and `_assert` or `_wassert` in a PE. snmalloc's own checks do not go through
# that handler and leave their message format instead. snmalloc is linked into
# the PE DLLs and the Unix dylib, and the message check runs on every file. The
# tools are the toolchain's llvm-tools, which `make setup-rust` installs; a tool
# that fails fails the gate. `PRODUCTION_ASSERT_CHECK` names the files; every
# production install leaf (the ARM64X one included) and `bundle` run it on what
# they ship, and `production-assert-gate` runs it on the files
# `ASSERT_GATE_FILES` names, the ARM64X pair among them. That target refuses
# to run without PROD=1, because its default files would otherwise be the
# `release` build, which is not held to this rule.
PRODUCTION_ASSERT_TOOLS = $(shell rustc +$(RUST_STABLE) --print sysroot)/lib/rustlib/$(UNIX_NATIVE_TARGET)/bin
define PRODUCTION_ASSERT_GATE
for f in $(1); do \
	case $$f in \
	*.dll) imports=$$($(PRODUCTION_ASSERT_TOOLS)/llvm-readobj --coff-imports $$f) || { echo "production-assert-gate: cannot read the imports of $$f" >&2; exit 1; } ; \
	       hits=$$(printf '%s\n' "$$imports" | sed -n 's/^ *Symbol: \(_w\{0,1\}assert\) (.*/\1/p') ;; \
	*)     imports=$$($(PRODUCTION_ASSERT_TOOLS)/llvm-nm -u $$f) || { echo "production-assert-gate: cannot read the imports of $$f" >&2; exit 1; } ; \
	       hits=$$(printf '%s\n' "$$imports" | grep -x -E '_+assert_rtn') ;; \
	esac ; \
	if [ -n "$$hits" ]; then echo "production-assert-gate: $$f imports the C assertion handler $$hits: a C or C++ object was built without NDEBUG" >&2; exit 1; fi ; \
	if LC_ALL=C grep -a -q -F 'assert fail: {} in {} on {} ' $$f; then echo "production-assert-gate: $$f carries snmalloc's assertion message: snmalloc was built without NDEBUG" >&2; exit 1; fi ; \
done
endef
PRODUCTION_ASSERT_CHECK = $(if $(filter production,$(PROFILE)),$(call PRODUCTION_ASSERT_GATE,$(1)))

ASSERT_GATE_FILES ?= $(OUT_i386)/d3d9.dll $(OUT_i386)/d3d8.dll $(OUT_i386)/mtld3d.dll \
	$(OUT_arm64x)/d3d9.dll $(OUT_arm64x)/mtld3d.dll $(OUT_unix_arm64)/mtld3d.so
production-assert-gate:
	$(if $(filter production,$(PROFILE)),,@echo "production-assert-gate: checks production builds; run it with PROD=1" >&2; exit 2)
	$(call PRODUCTION_ASSERT_GATE,$(ASSERT_GATE_FILES))

# The check that the DLL $(1) exports every entry of its `.def`, $(2), by
# default `windows/d3d9/d3d9.def`, at its ordinal, under its name or under none for a `NONAME` entry, in every
# half of the image (both halves of an ARM64X one). A linker may drop an entry
# of the `.def` without a word when it does not name the symbol the compiler
# exports (the i686 link did, until build.rs gave it decorated names), which
# leaves the export reachable by name at whatever ordinal the linker picked.
# Exports the `.def` does not list (`DllMain`) are not checked. Every PE leg
# runs it on the image it links.
define EXPORT_ORDINAL_GATE
dll=$(1) ; def=$(or $(2),windows/d3d9/d3d9.def) ; tools=$(PRODUCTION_ASSERT_TOOLS) ; \
table=$$($$tools/llvm-readobj --coff-exports $$dll) || { echo "export-ordinal-gate: cannot read the exports of $$dll" >&2; exit 1; } ; \
halves=$$(printf '%s\n' "$$table" | grep -c '^ *Format: COFF-') ; \
[ -n "$$table" ] && [ "$$halves" -ge 1 ] || { echo "export-ordinal-gate: no export table read from $$dll" >&2; exit 1; } ; \
actual=$$(printf '%s\n' "$$table" | awk '/Ordinal:/ { ord = $$2; name = "-" } /Name:/ { if (NF > 1) name = $$2 } \
	/RVA:/ { if ($$2 != "0x0") print ord, name }') ; \
expected=$$(awk '/^EXPORTS/ { on = 1; next } on { sub(/;.*/, "") } on && NF == 1 { print "none", $$1 } \
	on && NF >= 2 { ord = $$2; sub(/^@/, "", ord); print ord, ($$3 == "NONAME" ? "-" : $$1) }' $$def) ; \
[ -n "$$expected" ] || { echo "export-ordinal-gate: $$def lists no export" >&2; exit 1; } ; \
printf '%s\n' "$$expected" | while read -r ord name; do \
	[ "$$ord" != none ] || { echo "export-ordinal-gate: $$def gives $$name no ordinal" >&2; exit 1; } ; \
	found=$$(printf '%s\n' "$$actual" | grep -c -x "$$ord $$name") ; \
	[ "$$found" = "$$halves" ] || { echo "export-ordinal-gate: $$dll exports ordinal $$ord as $$name in $$found of its $$halves halves, as $$def has it:" >&2; \
		printf '%s\n' "$$actual" | grep -E "^$$ord |[ ]$$name$$" >&2; exit 1; } ; \
done || exit 1
endef

# The file and product version of `d3d9.dll` and `d3d8.dll`: the version Wine's
# own d3d9 and d3d8 carry, so a program that reads the DirectX version from the
# file (`GetFileVersionInfo`) gets the answer it gets under Wine's d3d9. Each PE
# leg compiles `windows/version.rc`, which holds the rest of the resource, into
# one `.res` per DLL (D3D_VERSION_RES: $(1) = the DLL's name, $(2) = the `.res`)
# and links it in. llvm-rc runs the clang beside it as the preprocessor that
# fills in the defines. A `.res` holds no time stamp and LLD writes zero for the
# resource directory's, so a link of the same inputs stays the same bytes.
D3D_FILE_VERSION := 5.3.1.904
COMMA := ,
define D3D_VERSION_RES
'$(LLVM_MINGW)/bin/llvm-rc' -DD3D_FILE_VERSION=$(subst .,$(COMMA),$(D3D_FILE_VERSION)) \
	'-DD3D_FILE_VERSION_STR="$(D3D_FILE_VERSION)"' '-DD3D_FILE_NAME="$(1).dll"' \
	-FO $(2) windows/version.rc
endef

# The check that the DLL $(1) carries a VERSIONINFO resource whose fixed part
# gives D3D_FILE_VERSION as both file and product version. It reads the
# resource data `llvm-readobj` dumps as one hex string and looks for the
# VS_FIXEDFILEINFO signature followed by its structure version and the two
# versions. Each version is two little-endian 32-bit halves, so the bytes of
# each half's low word (the minor or the build number) come first. The PE legs
# run it on every `d3d9.dll` and `d3d8.dll` they link, and `bundle` on each copy
# it packs.
define D3D_VERSION_GATE
dll=$(1) ; \
dump=$$($(PRODUCTION_ASSERT_TOOLS)/llvm-readobj --coff-resources $$dll) || { echo "d3d-version-gate: cannot read the resources of $$dll" >&2; exit 1; } ; \
expected=$$(awk -v v=$(D3D_FILE_VERSION) 'BEGIN { split(v, p, "."); \
	w = sprintf("%02X%02X%02X%02X%02X%02X%02X%02X", p[2] % 256, int(p[2] / 256), p[1] % 256, int(p[1] / 256), \
		p[4] % 256, int(p[4] / 256), p[3] % 256, int(p[3] / 256)); \
	print "BD04EFFE00000100" w w }') ; \
data=$$(printf '%s\n' "$$dump" | awk '/^ *[0-9A-F]+: / { sub(/^ *[0-9A-F]+: /, ""); sub(/ *\|.*/, ""); gsub(/ /, ""); printf "%s", $$0 }') ; \
case "$$data" in *"$$expected"*) ;; \
*) echo "d3d-version-gate: $$dll carries no VERSIONINFO resource with file and product version $(D3D_FILE_VERSION)" >&2; exit 1 ;; esac
endef

# The probe every install leaf waits for, which make runs once however many
# leaves an invocation takes.
hybrid-winebuild-check:
	$(HYBRID_WINEBUILD_CHECK)

install-windows-i686: $(if $(STAGE),,windows-i686) hybrid-winebuild-check
	$(call PRODUCTION_ASSERT_CHECK,$(OUT_i386)/d3d9.dll $(OUT_i386)/d3d8.dll $(OUT_i386)/mtld3d.dll)
	for dir in $(INSTALL_DIRS); do \
		$(call WINE_ARM64_CHECK,$$dir) ; \
		$(call PE_PAIR_INSTALL,$$dir,$(OUT_i386),i386-windows,i686-windows) ; \
	done

# The 64-bit markers in `aarch64-windows` default to AMD64 (`x86_64-windows`),
# which HYBRID_MARKER_RULE replaces with the hybrid one where it applies.
install-windows-arm64x: $(if $(STAGE),,windows-arm64x) hybrid-winebuild-check
	$(call PRODUCTION_ASSERT_CHECK,$(OUT_arm64x)/d3d9.dll $(OUT_arm64x)/mtld3d.dll)
	for dir in $(INSTALL_DIRS); do \
		$(call WINE_ARM64_CHECK,$$dir) ; \
		$(call PE_PAIR_INSTALL,$$dir,$(OUT_arm64x),aarch64-windows,x86_64-windows) ; \
	done

install-unix-arm64: $(if $(STAGE),,unix-arm64) hybrid-winebuild-check
	$(call PRODUCTION_ASSERT_CHECK,$(OUT_unix_arm64)/mtld3d.so)
	for dir in $(INSTALL_DIRS); do \
		$(call WINE_ARM64_CHECK,$$dir) ; \
		$(call UNIX_INSTALL,$$dir,$(OUT_unix_arm64),$(UNIX_WINEDIR_arm64)) ; \
	done

# The install of a tree a leg sets up for itself (LEG_TREE_SETUP, below), a
# clone of WINE_SDK, from the build directories it names rather than from the
# OUT_* ones: the i686 pair into `i386-windows`, the ARM64X pair into
# `aarch64-windows`, behind markers of the rule PE_PAIR_INSTALL applies, and
# the `mtld3d.so` into `aarch64-unix`. As for every builtin, what it installs
# reaches only a prefix created afterwards, and every leg tree creates its own.
# $(1) = the tree's Wine root, $(2) = the build directory of the i686 pair,
# $(3) = that of the ARM64X pair, or empty for none, $(4) = that of the
# `mtld3d.so`.
define LEG_INSTALL
dir="$(1)" ; $(call WINE_ARM64_CHECK,$$dir) ; \
$(call PE_PAIR_INSTALL,$$dir,$(2),i386-windows,i686-windows) ; \
$(if $(3),$(call PE_PAIR_INSTALL,$$dir,$(3),aarch64-windows,x86_64-windows) ; )\
$(call UNIX_INSTALL,$$dir,$(4),$(UNIX_WINEDIR_arm64))
endef

# Distribution bundle, serving both install routes (see INSTALL.md, which is
# shipped inside): wine/ mirrors a Wine installation's lib/wine/ with every
# PE builtin-marked (drop-in for a Wine tree the user owns), while native/
# holds the unmarked d3d9.dll for the DLL-override route (required on
# CrossOver). The fake placeholders are the prefix markers for the custom
# mtld3d builtin name. wine/ carries the i686 pair in `i386-windows`, the
# ARM64X pair in `aarch64-windows` and the arm64 unix `.so`, as `install`
# lays them out. native/ holds the unmarked d3d9.dll of both builds, the
# ARM64X one for a 64-bit game. The 64-bit prefix marker in `system32-arm64/`
# is the ARM64X build's hybrid one, which a native ARM64 process accepts as
# well as an x64 one, and the 32-bit marker is in `syswow64/`.
#
# Three archives come out of one run: the bundle users install, the same
# binaries as a plugin for NotProton, and the symbols that make a crash report
# from one of them readable.
bundle: all
	$(call PRODUCTION_ASSERT_CHECK,$(ASSERT_GATE_FILES))
	rm -rf $(BUNDLE_STAGE) $(BUNDLE_OUT) $(NOTPROTON_STAGE) $(NOTPROTON_OUT) $(DEBUG_STAGE) $(DEBUG_OUT)
	mkdir -p $(BUNDLE_STAGE)/wine/i386-windows
	mkdir -p $(BUNDLE_STAGE)/wine/aarch64-windows
	mkdir -p $(BUNDLE_STAGE)/wine/$(UNIX_WINEDIR_arm64)
	mkdir -p $(BUNDLE_STAGE)/native/i386-windows
	mkdir -p $(BUNDLE_STAGE)/native/aarch64-windows
	mkdir -p $(BUNDLE_STAGE)/prefix-markers/syswow64
	mkdir -p $(BUNDLE_STAGE)/prefix-markers/system32-arm64
	cp -c $(OUT_i386)/mtld3d.dll           $(BUNDLE_STAGE)/wine/i386-windows/
	cp -c $(OUT_i386)/d3d9.dll             $(BUNDLE_STAGE)/wine/i386-windows/
	cp -c $(OUT_i386)/d3d8.dll             $(BUNDLE_STAGE)/wine/i386-windows/
	cp -c $(OUT_arm64x)/mtld3d.dll         $(BUNDLE_STAGE)/wine/aarch64-windows/
	cp -c $(OUT_arm64x)/d3d9.dll           $(BUNDLE_STAGE)/wine/aarch64-windows/
	# Markers live outside wine/, and already carry the name they need in the
	# prefix, so both routes are a plain copy into the matching system dir with
	# no rename. Keeping them out of wine/ is what stops `cp -R wine/*` from
	# dragging them onto the builtin search path, where wineboot would stamp a
	# second, useless marker under the name "mtld3d.fake.dll".
	cp -c $(OUT_i386)/mtld3d.fake.dll      $(BUNDLE_STAGE)/prefix-markers/syswow64/mtld3d.dll
	cp -c $(OUT_arm64x)/mtld3d.fake.dll    $(BUNDLE_STAGE)/prefix-markers/system32-arm64/mtld3d.dll
	$(WINEBUILD) --builtin $(BUNDLE_STAGE)/wine/i386-windows/d3d9.dll
	$(WINEBUILD) --builtin $(BUNDLE_STAGE)/wine/i386-windows/d3d8.dll
	$(WINEBUILD) --builtin $(BUNDLE_STAGE)/wine/aarch64-windows/d3d9.dll
	cp -c $(OUT_unix_arm64)/mtld3d.so      $(BUNDLE_STAGE)/wine/$(UNIX_WINEDIR_arm64)/
	cp -c $(OUT_i386)/d3d9.dll             $(BUNDLE_STAGE)/native/i386-windows/
	cp -c $(OUT_i386)/d3d8.dll             $(BUNDLE_STAGE)/native/i386-windows/
	cp -c $(OUT_arm64x)/d3d9.dll           $(BUNDLE_STAGE)/native/aarch64-windows/
	for f in $(BUNDLE_STAGE)/wine/i386-windows/d3d9.dll $(BUNDLE_STAGE)/wine/i386-windows/d3d8.dll \
	         $(BUNDLE_STAGE)/wine/aarch64-windows/d3d9.dll $(BUNDLE_STAGE)/native/i386-windows/d3d9.dll \
	         $(BUNDLE_STAGE)/native/i386-windows/d3d8.dll $(BUNDLE_STAGE)/native/aarch64-windows/d3d9.dll ; do \
		$(call D3D_VERSION_GATE,$$f) ; \
	done
	cp -c $(CURDIR)/mtld3d.conf            $(BUNDLE_STAGE)/
	cp -c $(CURDIR)/INSTALL.md             $(BUNDLE_STAGE)/
	cp -c $(CURDIR)/LICENSE                $(BUNDLE_STAGE)/
	# The identity every binary stamps has to be this build's: a bundle
	# assembled from a stale target dir is how a release ships DLLs naming the
	# previous tag, and the archive itself cannot show that. A binary carries
	# exactly one of these, so finding this one is enough. The prefix markers
	# are winebuild placeholders holding no code, so they carry no stamp and
	# are not swept.
	for f in $(BUNDLE_STAGE)/wine/i386-windows/*.dll \
	         $(BUNDLE_STAGE)/wine/aarch64-windows/*.dll \
	         $(BUNDLE_STAGE)/wine/$(UNIX_WINEDIR_arm64)/mtld3d.so ; do \
		LC_ALL=C grep -a -q -F "$(BUILD_ID)" $$f || { echo "bundle: $$f is not stamped $(BUILD_ID); it was built at another commit, rebuild it" >&2; exit 1; } ; \
	done
	tar -cJf $(BUNDLE_OUT) -C $(BUNDLE_STAGE) wine native prefix-markers mtld3d.conf INSTALL.md LICENSE
	scripts/bundle-notproton.sh '$(BUNDLE_STAGE)' '$(BUILD_ID)' '$(NOTPROTON_STAGE)' '$(NOTPROTON_OUT)'
	# The symbols for exactly these binaries, as a third archive. Laid out by
	# arch alone, with no wine/native split: debug info has no install route, and
	# the two d3d9.dll flavors are one binary with one `.pdb`.
	mkdir -p $(DEBUG_STAGE)/i386-windows
	mkdir -p $(DEBUG_STAGE)/aarch64-windows
	mkdir -p $(DEBUG_STAGE)/$(UNIX_WINEDIR_arm64)
	echo $(BUILD_ID)                    > $(DEBUG_STAGE)/BUILD
	cp -c $(OUT_i386)/d3d9.pdb             $(DEBUG_STAGE)/i386-windows/
	cp -c $(OUT_i386)/d3d8.pdb             $(DEBUG_STAGE)/i386-windows/
	cp -c $(OUT_i386)/mtld3d.pdb           $(DEBUG_STAGE)/i386-windows/
	cp -c $(OUT_arm64x)/d3d9.pdb           $(DEBUG_STAGE)/aarch64-windows/
	cp -c $(OUT_arm64x)/mtld3d.pdb         $(DEBUG_STAGE)/aarch64-windows/
	$(call clone_tree,$(OUT_unix_arm64)/mtld3d.so.dSYM,$(DEBUG_STAGE)/$(UNIX_WINEDIR_arm64)/mtld3d.so.dSYM)
	tar -cJf $(DEBUG_OUT) -C $(DEBUG_STAGE) BUILD i386-windows aarch64-windows $(UNIX_WINEDIR_arm64)

# The test hand-off (see STAGE above). Each tar is a plain one, since the
# artifact store drops execute bits and the `.dSYM` directories otherwise.
#
# `stage-build` holds the install inputs laid out exactly as the OUT_* dirs
# hold them and the e2e and conformance runners, all out of `all`.
stage-build: all
	rm -rf $(addprefix $(STAGE_DIR)/,$(STAGE_BUILD_DIRS)) $(STAGE_BUILD_OUT) $(STAGE_OUT)
	mkdir -p $(STAGE_DIR)/i386-windows $(STAGE_DIR)/aarch64-windows $(STAGE_DIR)/$(UNIX_WINEDIR_arm64)
	mkdir -p $(STAGE_DIR)/e2e/arm64 $(STAGE_DIR)/conformance/arm64
	cp -c $(OUT_i386)/mtld3d.dll $(OUT_i386)/mtld3d.pdb $(OUT_i386)/mtld3d.fake.dll \
		$(OUT_i386)/d3d9.dll $(OUT_i386)/d3d9.pdb $(OUT_i386)/d3d8.dll $(OUT_i386)/d3d8.pdb \
		$(STAGE_DIR)/i386-windows/
	cp -c $(OUT_arm64x)/mtld3d.dll $(OUT_arm64x)/mtld3d.pdb $(OUT_arm64x)/mtld3d.fake.dll \
		$(OUT_arm64x)/d3d9.dll $(OUT_arm64x)/d3d9.pdb $(STAGE_DIR)/aarch64-windows/
	cp -c $(OUT_unix_arm64)/mtld3d.so $(STAGE_DIR)/$(UNIX_WINEDIR_arm64)/
	$(call clone_tree,$(OUT_unix_arm64)/mtld3d.so.dSYM,$(STAGE_DIR)/$(UNIX_WINEDIR_arm64)/mtld3d.so.dSYM)
	cd unix && cargo +$(RUST_STABLE) build --profile $(PROFILE) -p mtld3d-e2e --target $(UNIX_TARGET_arm64)
	cp -c unix/target/$(UNIX_TARGET_arm64)/$(PROFILE)/mtld3d-e2e $(STAGE_DIR)/e2e/arm64/
	cd unix && cargo +$(RUST_STABLE) build --profile $(PROFILE) -p mtld3d-conformance --target $(UNIX_TARGET_arm64)
	cp -c unix/target/$(UNIX_TARGET_arm64)/$(PROFILE)/mtld3d-conformance $(STAGE_DIR)/conformance/arm64/
	tar -cf $(STAGE_BUILD_OUT) -C $(STAGE_DIR) $(STAGE_BUILD_DIRS)

# `stage-tests` holds the e2e test binaries per PE arch, built in the order
# i686, x86_64, aarch64; a failed build stages no arch after it. The x86_64
# binaries are the x64 suite the x86_64 legs run as ARM64EC processes, and
# the aarch64 ones the native ARM64 leg's. They import `d3d9.dll` by name
# (`raw-dylib`) and link nothing `all` builds, so they need no layer build:
# only the Wine's link archives and llvm-mingw's CRT, which their build
# script reads. After them, in `native-d3d/`, the native `libd3d9.dylib` of
# `$(PROFILE)`, the profile `stage-build` builds the layer in, with its
# `.dSYM`, and the macOS e2e test binary beside it, as `test-e2e-native-d3d`
# runs them; a failed build of any test binary stages nothing there.
stage-tests: native-d3d
	$(WINE_SDK_REQUIRE)
	$(LLVM_MINGW_REQUIRE)
	$(call ARM64X_REQUIRE_TARGETS,$(PE_x64))
	rm -rf $(addprefix $(STAGE_DIR)/,$(STAGE_TESTS_DIRS)) $(STAGE_TESTS_OUT) $(STAGE_OUT)
	mkdir -p $(STAGE_DIR)/tests/i686 $(STAGE_DIR)/tests/x86_64 $(STAGE_DIR)/tests/aarch64
	$(call E2E_EXES_ASSIGN,$(call E2E_EXES,$(PE_i386))); cp -c $$exes $(STAGE_DIR)/tests/i686/
	$(call E2E_EXES_ASSIGN,$(call E2E_EXES,$(PE_x64))); cp -c $$exes $(STAGE_DIR)/tests/x86_64/
	$(call E2E_EXES_ASSIGN,$(call E2E_EXES,$(PE_arm64))); cp -c $$exes $(STAGE_DIR)/tests/aarch64/
	$(call NATIVE_E2E_INTO,$(STAGE_DIR)/native-d3d)
	$(DSYMUTIL) '$(STAGE_DIR)/native-d3d/libd3d9.dylib'
	tar -cf $(STAGE_TESTS_OUT) -C $(STAGE_DIR) $(STAGE_TESTS_DIRS)

# Both halves, and the whole stage in one tar (see STAGE above).
stage: stage-build stage-tests
	tar -cf $(STAGE_OUT) -C $(STAGE_DIR) $(STAGE_BUILD_DIRS) $(STAGE_TESTS_DIRS)

# E2E test environment overrides (the global exports above target the game):
#   - shaderCache.enable=false: a cache one run left would prewarm shaders the
#     next one means to build live, and the suite's processes must not race it.
#   - shader.asyncCompile=false: a draw whose build is in flight is kept in
#     its frame, whose submission waits for the build, instead of being left
#     out, so a test's first frame shows every draw it made. The builds still
#     run on the worker threads, which the waiting encoder steals from, so
#     the suite exercises them either way;
#     `async_compile.rs` turns the option on for the frames it leaves out.
#   - color.hdr.enable=false    the shipped default is on, and it resolves off
#     the running machine's panel, so leaving it would make the suite take the
#     HDR present route on an EDR Mac and the SDR one elsewhere. Pin it so the
#     results mean the same thing everywhere; the HDR route is exercised by real
#     runs and by the present-pipeline tests, not by the e2e assertions.
#   - debug.mainThreadChecker=true loads Apple's Main Thread Checker into each
#     test process, so an AppKit call off the main thread fails the run where
#     it is made (MTC_CRASH_ON_REPORT, exported above) instead of surfacing as
#     a rare death later in Wine's own code.
#   - WINEDEBUG= (empty)        — silence the +msync debug channel's per-call spam.
# MTL_DEBUG_LAYER stays on (inherited) so Metal API misuse fails the tests;
# MTL_HUD_ENABLED stays off (inherited), for the reason given beside it.
#
# SCALE=<n> runs the e2e suite at `render.scale = <n>` instead of the identity,
# rasterizing the back buffer smaller than the resolution D3D9 reports and
# letting MetalFX resolve it. It appends that key to the suite's configuration
# below and turns off fail-fast (E2E_FLAGS). Every coordinate the suite asserts
# on is in the reported space, so a passing scaled run is the evidence that the
# logical and render spaces stayed separate. CI's scaled leg runs
# `make test-e2e-i686 SCALE=0.75`; try 0.5 and a non-dividing 0.67 too, since
# those catch rounding that a clean fraction hides.
#
# SHADER_LANGUAGE=<msl|air> runs the e2e suite at that `shader.language`, and
# the conformance legs too (`conformance_leg`, below). Unset leaves the layer's
# default; any other value stops the make while it parses. No assertion depends
# on the language, so fail-fast stays as it is. `make test SHADER_LANGUAGE=air`
# is every leg with the shaders built from AIR.
#
# LOG_DIR=<absolute unix path> puts every test process's log file (and its GPU
# traces) in one directory instead of beside each test binary, so a machine
# that is only reachable through its artifacts (a CI runner) can hand the logs
# back, which every CI end-to-end leg does. The layer of a Wine leg reads the
# directory on the PE side, where the unix root is drive Z; the native leg's
# layer reads the path as it is. The runner writes the whole
# stderr of every process that died there beside those logs and moves the
# layer's log of that process next to it, out of the layer's own retention.
# Abnormal exits after complete test reports also keep captured stdout, stderr
# and exit status together in a .process-log file, without changing verdicts.
# Ten files of each kept kind are kept per directory, and the layer keeps ten
# logs of each test binary.
MTLD3D_CONF_TEST_COMMON := shaderCache.enable=false;shader.asyncCompile=false;color.hdr.enable=false;debug.mainThreadChecker=true$(if $(SCALE),;render.scale=$(SCALE))$(if $(SHADER_LANGUAGE),;shader.language=$(SHADER_LANGUAGE))
MTLD3D_CONF_TEST := $(MTLD3D_CONF_TEST_COMMON)$(if $(LOG_DIR),;log.dir=Z:$(LOG_DIR))
MTLD3D_CONF_TEST_NATIVE := $(MTLD3D_CONF_TEST_COMMON)$(if $(LOG_DIR),;log.dir=$(LOG_DIR))
# Quoted: the config separator is `;`, which the shell would otherwise read as
# a command separator and run the rest of the line as its own command.
MTLD3D_TEST_ENV := MTLD3D_CONFIG='$(MTLD3D_CONF_TEST)' WINEDEBUG=
MTLD3D_TEST_ENV_NATIVE := MTLD3D_CONFIG='$(MTLD3D_CONF_TEST_NATIVE)'

# Every leg that needs a prefix depends on `install-windows-*` first, so
# `mtld3d.dll` is already in lib/wine when wineboot creates the prefix and
# wine.inf's `11,,*` wildcard stamps its marker along with every other builtin.
# A prefix that predates the install does not get one and cannot load mtld3d;
# `wineboot -u`, or deleting it and re-running, fixes that.
#
# The output goes to a file and is shown only on failure. Not to a pipe: Wine
# hands a new process the stdin and stdout its parent asks for but always its
# parent's stderr, and wineserver keeps its own, so every process of the
# session the call boots holds the write end, and a pipe would end only when
# the whole session has, never when `reg` has. A session that does not end
# would hold it forever. With the file, `reg` returning is the end of the call.
# A call that succeeds leaves the session to the `wineserver -k` the recipe
# runs after it; one that fails ends the session itself with `wineserver -k`,
# which kills a server that does not exit within about ten seconds.
#
# Bounded by WINE_REG_ADD_TIMEOUT seconds. Past it the call prints what `reg`
# said so far, lists and samples the Wine processes still running
# (WINE_SESSION_REPORT), kills `reg` and fails. The state is polled through ps
# rather than `kill -0`, which reports a child that has exited but is not yet
# reaped as running.
# $(1) = the `reg add` arguments.
define WINE_REG_ADD
log=$$(mktemp "$${TMPDIR:-/tmp}/mtld3d-reg-add.XXXXXX") || exit 1; \
$(WINE_LOADER) reg add $(1) </dev/null >"$$log" 2>&1 & pid=$$!; timed_out=; \
deadline=$$(($$(date +%s) + $(WINE_REG_ADD_TIMEOUT))); \
while :; do \
	case "$$(ps -o stat= -p $$pid 2>/dev/null)" in ''|Z*) break ;; esac; \
	[ "$$(date +%s)" -lt $$deadline ] || { \
		echo "wine reg add $(1) did not finish in $(WINE_REG_ADD_TIMEOUT) s; what it said so far:" >&2; cat "$$log" >&2; \
		$(WINE_SESSION_REPORT); \
		kill -9 $$pid 2>/dev/null; timed_out=1; break; \
	}; \
	sleep 0.2; \
done; \
wait $$pid 2>/dev/null; status=$$?; \
if [ -n "$$timed_out" ]; then status=1; \
elif [ $$status -ne 0 ]; then echo "wine reg add $(1) failed:" >&2; cat "$$log" >&2; fi; \
rm -f "$$log"; \
[ $$status -eq 0 ] || $(WINE_SERVER) -k >/dev/null 2>&1; \
exit $$status
endef

# How long one `reg add` of `configure-test-prefix-session` may take. The first
# one creates the prefix, which takes up to 24 s on a hosted runner; this is
# about three times that, so a creation that hangs fails the leg with an
# account of where it waits, well inside the job's budget.
WINE_REG_ADD_TIMEOUT := 70

# Lists on stderr the processes of the Wine session in TEST_PREFIX, with a
# `sample` of each. A process belongs to it when its cwd is in the prefix or it
# maps an image out of the Wine tree WINE_LOADER is in: a service process
# carries a Windows path as its name, which says nothing (`clean_isolated_at`
# recognises them the same way). Both paths are resolved first, since lsof
# reports resolved ones. One logical shell line.
define WINE_SESSION_REPORT
prefix=$$(cd '$(TEST_PREFIX)' 2>/dev/null && pwd -P); \
tree=$$(cd '$(dir $(WINE_LOADER))..' 2>/dev/null && pwd -P); \
pids=$$(lsof -n -P -w -d cwd,txt -F pn 2>/dev/null \
	| awk -v prefix="$$prefix" -v tree="$$tree" 'function under(path, root) { return root != "" && (path == root || index(path, root "/") == 1) } /^p/ { pid = substr($$0, 2); next } /^n/ { path = substr($$0, 2); if (under(path, prefix) || under(path, tree)) print pid }' \
	| sort -un); \
if [ -z "$$pids" ]; then echo "no process of the Wine session in $(TEST_PREFIX) is running" >&2; else \
	echo "the processes of the Wine session in $(TEST_PREFIX):" >&2; \
	ps -o pid,ppid,stat,etime,command -p "$$(echo $$pids | tr ' ' ',')" >&2; \
	sampled=$$(mktemp "$${TMPDIR:-/tmp}/mtld3d-sample.XXXXXX") || exit 1; \
	for p in $$pids; do \
		echo "== sample of $$p" >&2; \
		sample $$p 1 -mayDie -file "$$sampled" >/dev/null 2>&1 && cat "$$sampled" >&2 || echo "sample of $$p failed" >&2; \
	done; \
	rm -f "$$sampled"; \
fi
endef

# Reads one value back through the running wineserver, so the answer is the
# session's own rather than what the prefix last flushed to disk. False for a
# value that is absent, and for one that holds anything else. Wine's own
# chatter goes to stderr and is dropped; `reg query` prints the value name, its
# type and its data on one line, and ends that line the Windows way, so the
# pattern has to allow the carriage return the data is followed by.
# $(1) = the key, $(2) = the value name, $(3) = the data it must hold.
define WINE_REG_IS
$(WINE_LOADER) reg query $(1) /v $(2) 2>/dev/null | grep -qE '^[[:space:]]*$(2)[[:space:]]+REG_[A-Z]+[[:space:]]+$(3)[[:space:]]*$$'
endef

# Reads one value out of the prefix's registry file instead, with no wineserver
# at all, so it is the prefix's answer only while no server holds the prefix:
# a running server writes the file when it likes. Wine keeps HKCU in `user.reg`,
# one section per key opening with the key's name in brackets, its backslashes
# doubled, and the time it was written, then one `"<name>"=<data>` line per
# value. The key and the line reach awk through the environment, which leaves
# backslashes as they are. False when the file or the value is absent.
# $(1) = the key under HKCU as the file spells it, $(2) = the whole value line.
define WINE_REG_FILE_IS
KEY='[$(1)]' LINE='$(2)' awk 'substr($$0, 1, 1) == "[" { here = ($$0 == ENVIRON["KEY"] || index($$0, ENVIRON["KEY"] " ") == 1) } here && $$0 == ENVIRON["LINE"] { found = 1 } END { exit !found }' '$(TEST_PREFIX)/user.reg' 2>/dev/null
endef


# Pin the prefix's display state for the tests, once per prefix rather than
# once per leg.
#
# Configuring ends the prefix's wineserver, so a leg that does it beside a
# running leg takes down the server that leg's test processes are attached to,
# and they end with their tests unaccounted for. Two guards make that
# impossible. `lockf` holds an exclusive flock(2) on a file in the prefix for
# the sub-make, waits for whoever holds it, and drops it when that sub-make
# ends however it ends, so a leg killed mid-configure leaves no stale lock. And
# the sub-make configures nothing when the prefix is already configured, which
# it is from the first leg of a checkout on.
#
# The conformance runner takes the same lock (flock(2), which is what `lockf`
# holds) when it ends and boots the prefix's server itself: after a subtest
# that reports a display-mode restore win32u refused, which leaves that mode
# as the session's desktop (unix/conformance/CONFORMANCE.md, "The test
# binaries"). The lock keeps a configure from booting a second server beside
# it, but the restart still ends the session for every run in this prefix.
#
# A Wine before Mach9 v0.8.0 is refused before the prefix is touched
# (WINE_MODESET_REQUIRE): nothing would keep the tests' mode-sets off the
# display. A make naming one of WINE_MODESET_GOALS refused it while it parsed;
# this check reads the loader's tree instead, so a leg in a tree of its own is
# checked against its clone, and a WINE_LOADER given apart from WINE_SDK
# against the Wine it names.
configure-test-prefix:
	[ -x '$(WINE_LOADER)' ] || { echo "$(WINE_LOADER) is no Wine loader; WINE_SDK names the Wine the test, conformance and benchmark legs run under" >&2; exit 2; }
	tree=$$(dirname "$$(dirname '$(WINE_LOADER)')"); $(call WINE_MODESET_REQUIRE,$$tree)
	mkdir -p $(TEST_PREFIX)
	lockf -k $(TEST_PREFIX_LOCK) $(MAKE) configure-test-prefix-locked

# Runs only while that lock is held. A prefix whose persistent wineserver is up
# and whose two keys read back through it is configured, and there is nothing
# to restart. `wineserver -k0` is the server probe: it sends signal 0 to
# whatever holds the server's lock file, so it reports whether a server runs
# without touching one and without blocking, which `-w` cannot do here since
# the persistent server below never terminates on its own. The answer cannot go
# stale between the probe and the decision: the lock is what a leg holds while
# it ends and reboots a server, so nothing can be mid-boot here, and a probe
# that finds no server also proves this prefix has no test process attached to
# one.
#
# A prefix with no server whose registry file already holds the two values
# (a clone of a configured prefix, or one whose server a finished run stopped)
# needs no session to write them and so no restart: the server it boots reads
# them before it enumerates the display. It only needs its persistent server
# started, which saves the reg-add session and the restart after it, the
# larger part of configuring on a fresh clone.
configure-test-prefix-locked:
	if $(WINE_SERVER) -k0 >/dev/null 2>&1 \
		&& $(call WINE_REG_IS,'HKCU\Software\Wine\WineDbg',ShowCrashDialog,0x0) \
		&& $(call WINE_REG_IS,'HKCU\Software\Wine\Mac Driver',RetinaMode,Y); \
	then exit 0; fi; \
	if ! $(WINE_SERVER) -k0 >/dev/null 2>&1 \
		&& $(call WINE_REG_FILE_IS,Software\\Wine\\WineDbg,"ShowCrashDialog"=dword:00000000) \
		&& $(call WINE_REG_FILE_IS,Software\\Wine\\Mac Driver,"RetinaMode"="Y"); \
	then $(MAKE) configure-test-prefix-boot; exit; fi; \
	$(MAKE) configure-test-prefix-session

# The persistent server and the boot the session ends with, alone and loud:
# on this path no `reg add` has shown that Wine runs in the prefix, so a boot
# that fails, or leaves no server behind, fails the target with what wineboot
# said. Its output goes to a file rather than a pipe, since the residents
# wineboot leaves behind inherit it and would hold a pipe open forever.
configure-test-prefix-boot:
	$(WINE_SERVER) -p >/dev/null 2>&1 || { echo "wineserver -p for $(TEST_PREFIX) failed" >&2; exit 1; }
	log=$$(mktemp "$${TMPDIR:-/tmp}/mtld3d-wineboot.XXXXXX") || exit 1; \
	$(WINE_LOADER) wineboot </dev/null >"$$log" 2>&1 && $(WINE_SERVER) -k0 >/dev/null 2>&1; status=$$?; \
	[ $$status -eq 0 ] || { echo "wine wineboot in $(TEST_PREFIX) failed or left no server:" >&2; cat "$$log" >&2; }; \
	rm -f "$$log"; exit $$status

configure-test-prefix-session:
	# Keep automated tests non-interactive and independent of mutable prefix
	# display settings. RetinaMode keeps Win32 monitor geometry in the same
	# physical-pixel space as mtld3d's adapter modes. No registry value keeps
	# the tests' mode-sets off the physical display: compatdb's built-in
	# `emulate_modeset` rule (Mach9 v0.8.0 and later) does, in every process,
	# and wins over the registry's EmulateModeset. The first `reg add` also
	# creates the prefix if it does not exist yet, which is the case on a fresh
	# machine. Quiet when it works, since the prefix boot chatters; everything
	# Wine said when it does not, since that is the only account of why.
	$(call WINE_REG_ADD,'HKCU\Software\Wine\WineDbg' /v ShowCrashDialog /t REG_DWORD /d 0 /f)
	$(call WINE_REG_ADD,'HKCU\Software\Wine\Mac Driver' /v RetinaMode /t REG_SZ /d Y /f)
	# A wineserver session enumerates the display once, when its desktop
	# starts, and serves that geometry to every process in it afterwards. The
	# session the first `reg add` boots to create the prefix enumerates it
	# before RetinaMode is written, so a test process attaching to that session
	# reads monitor geometry in the point space rather than the physical-pixel
	# one the keys above pin. End it, so the next session enumerates with the
	# keys in place: `-k` shuts the server down cleanly, flushing the registry
	# on the way out, and `-w` covers the case where it had to be killed
	# outright. Both precede the persistent server below, which never
	# terminates on its own, so a `-w` after it would never return.
	-$(WINE_SERVER) -k >/dev/null 2>&1
	-$(WINE_SERVER) -w >/dev/null 2>&1
	# Pre-boot a persistent wineserver so individual test processes attach to it
	# instead of each paying boot cost (and briefly holding its stdio). Both
	# lines detach stdio: the persistent server (and the winedevice.exe residents
	# wineboot leaves behind) would otherwise inherit make's stdout/stderr and
	# hold a consumer pipe open forever, so `make test | ...` never sees EOF even
	# though make itself exited.
	-$(WINE_SERVER) -p >/dev/null 2>&1
	-$(WINE_LOADER) wineboot >/dev/null 2>&1

test: test-unit test-e2e-native-d3d test-e2e-i686 test-e2e-x86_64 test-e2e-arm64

# Host-native unit tests, built for this machine's native arch. Needs no
# install and no wine at all, which is why it is its own leg: the windows
# workspace singles out mtld3d-core (its other members are PE-only and can't
# build for the host target) and must override its i686 default, and turns on
# its `disk-cache` feature so the shader cache's tests run; the unix workspace
# already defaults to the host, so just run all of it. A failed test ends the
# run of its workspace; FAIL_FAST=0 runs the others first.
UNIT_FLAGS := $(if $(filter 0,$(FAIL_FAST)),--no-fail-fast)

test-unit:
	cd windows && cargo +$(RUST_STABLE) nextest run -p mtld3d-core -p mtld3d-types --features mtld3d-core/disk-cache --target $(UNIX_NATIVE_TARGET) $(UNIT_FLAGS)
	cd unix && cargo +$(RUST_STABLE) nextest run $(UNIT_FLAGS)

# The random shaders of the AIR tests, from seeds no other day has. Ignored in
# `test-unit`, since they take minutes, and run weekly by air-weekly.yml. A
# failing seed is printed with the call that repeats it on any day.
test-unit-random:
	cd windows && cargo +$(RUST_STABLE) nextest run -p mtld3d-core --features mtld3d-core/disk-cache --target $(UNIX_NATIVE_TARGET) --run-ignored only --no-fail-fast fresh_random

# Which faults of Metal that the AIR emitter works around this machine has, a
# `VERDICT <row>: fixed` or `VERDICT <row>: FAULT` line each and their number
# in a last `VERDICTS <count>`, which air-weekly.yml compares. Ignored in
# `test-unit`, since it depends on macOS and the GPU; a fault fails nothing.
test-unit-faults:
	cd windows && cargo +$(RUST_STABLE) nextest run -p mtld3d-core --features mtld3d-core/disk-cache --target $(UNIX_NATIVE_TARGET) --run-ignored only --no-capture metal_has_its_faults

# The e2e suite, one leg per build a game loads from WINE_SDK, each named
# after its test binaries: the i686 binaries against the i686 build
# (`test-e2e-i686`), and the x86_64 binaries against the ARM64X build
# (`test-e2e-x86_64`), whose ARM64EC half their x64 processes run. Each
# installs the build it exercises plus the arm64 `.so` into WINE_SDK (or its
# ISOLATED=1 clone) and boots the one prefix both share:
# the two builds go into different directories of the one tree, so the legs
# are independent jobs. `test-e2e-arm64` adds the aarch64 binaries as native
# ARM64 processes against the ARM64X build's ARM64 half, in a tree and prefix
# of its own (below).
#
# The suite is six test binaries per arch (`windows/tests/tests`: the
# one-process suite `e2e`, and `exit_code`, `unload`, `unload_after_device`,
# `snmalloc_drift` and `thread_exit`, which need a process of their own), and the runner in `unix/e2e` runs each once under
# Wine, every test of a binary on `JOBS` threads of that one process, each
# with its own device. Only a failure, a crash or a hang costs another
# process: the runner marks the test it attributes the end to and runs the
# rest again. So a leg is six Wine launches, and its report counts every
# test rather than stopping at a summary.
#
# JOBS=<n> is how many tests run at once, each on its own thread with its
# own device. A parallel run is the only thing here that keeps several devices
# alive at once, which is what a game does with a launcher or an overlay
# beside it, so it is what holds the per-device rule: what one device owns
# is keyed by that device, and a process-wide registry keyed without one
# hands two devices each other's work.
# Rendering tests use borderless windows: Wine builds a framed window's
# title bar and controls on the AppKit main thread, serializing the tests
# even when their windows stay hidden. Window-management tests explicitly
# keep framed windows so that their style and teardown paths stay covered.
#
# The default of 4 assumes a Wine with the winemac change that releases the
# D3DMetal client surfaces outside the window data lock. wine-build's arm64
# Wine is built from `arm64-patched`, which carries it.
# Without it the two locks are taken in both orders (`macdrv_DestroyWindow`
# holds the window data and takes win32u's surface lock,
# `update_client_surfaces` and `detach_client_surfaces` the other way
# round), so a window torn down on one thread while another thread creates,
# moves or destroys its own deadlocks the process. The report is still
# right there, because the watchdog charges the hang and runs the rest one
# at a time, but the suite takes minutes instead of ~10 s and JOBS=1 avoids
# it outright.
#
# TIMEOUT=<secs> is how long a process may go without reporting a result
# before the runner kills it and charges the hang to the test that was
# running (default 120, as in CI); the same bound covers a process that has
# closed stdout but will not exit. It stays above the harness's bound on one
# workload child (`CHILD_BOUND` in windows/tests/src/harness.rs), so a hung
# child is killed and reported by its test, with its log kept, before the
# runner kills the whole process. A process tree that keeps stderr open
# after the process is gone gets a one-second grace, not the bound: nothing
# it says after that is the test's.
#
# A scaled run reports the whole suite instead of stopping at the first
# failure, and FAIL_FAST=0 asks for that on any run. The point of `SCALE` is
# to survey which assertions still hold in the reported space, and one
# dependent test would otherwise hide every later test's behaviour there.
# The default run keeps fail-fast: there the first failure is a regression to
# fix, not a survey to read.
#
# A process silent for half of TIMEOUT, libtest's warnings about slow tests
# aside, has its state recorded while it still runs, before the runner kills
# it: a <binary>-<pid>.stall-log in the log directory, beside copies of the
# logs its children have open.
# SYSTEM_STACKS=1 adds the user and kernel stacks of those processes, of
# WindowServer and of the kernel, through `sudo -n spindump`. CI sets it; it
# needs a sudo that asks for no password.
#
# FILTER='<patterns>' narrows the run to the tests whose id (`<binary>::<test
# path>`, e.g. `e2e::msaa::resolve_counts_edge_pixels`) contains any of the
# whitespace-separated patterns: `msaa::` is one file, `stencil` every test
# with the word. A filter that selects nothing passes.
JOBS ?= 4
TIMEOUT ?= 120
E2E_FLAGS := --jobs $(JOBS) --timeout $(TIMEOUT) $(if $(filter 0,$(FAIL_FAST))$(SCALE),--no-fail-fast) $(if $(FILTER),--filter '$(FILTER)') $(if $(LOG_DIR),--log-dir '$(LOG_DIR)') $(if $(filter 1,$(SYSTEM_STACKS)),--system-stacks)

# The test binaries of one PE arch, from cargo's own account of what it built:
# `cargo test --no-run` prints one JSON message per artifact, and the test
# targets are the only ones with an executable. The JSON is held until Cargo
# succeeds, so a partial artifact list from a failed build never reaches a
# consumer. A glob over `deps/` would also pick up the stale hashes of earlier
# builds. --tests excludes examples, including the visible cursor probe, which
# are not libtest executables. Expanded inside a recipe, where the `$$(...)` is
# the shell's. From a stage the binaries are the staged ones. $(2) is extra
# cargo arguments (`make bench` names its profile).
define E2E_EXES_BUILD
cd windows && cargo +$(RUST_STABLE) test --tests --no-run -p mtld3d-tests --target $(1) --message-format=json-render-diagnostics
endef
define E2E_EXES
$$(output=$$(mktemp "$${TMPDIR:-/tmp}/mtld3d-e2e-exes.XXXXXX") || exit; \
	$(call E2E_EXES_BUILD,$(1)) $(2) > "$$output"; result_code=$$?; \
	if [ "$$result_code" -eq 0 ]; then \
		sed -n 's/^.*"executable":"\([^"]*\.exe\)".*/\1/p' "$$output"; result_code=$$?; \
	fi; \
	rm -f "$$output"; exit "$$result_code")
endef
define E2E_EXES_ASSIGN
exes="$(1)" || exit $$?
endef
# The macOS e2e test binary, for the native leg and the stage, from cargo's
# own account the same way: the JSON is held until cargo succeeded, and it has
# to name exactly one `e2e-<hash>` executable, wherever cargo put it (this
# toolchain puts a test binary with a custom entry under `build/.../out/`).
# Built in the test profile, as the PE test binaries are, against the dylib of
# `$(PROFILE)` it opens from beside itself.
define NATIVE_E2E_EXE_BUILD
cd windows && $(NATIVE_D3D_ENV) cargo +$(RUST_STABLE) test --no-run -p mtld3d-tests --test e2e --target $(UNIX_NATIVE_TARGET) --message-format=json-render-diagnostics
endef
define NATIVE_E2E_EXE
$$(output=$$(mktemp "$${TMPDIR:-/tmp}/mtld3d-native-e2e-exe.XXXXXX") || exit; \
	$(NATIVE_E2E_EXE_BUILD) > "$$output"; result_code=$$?; \
	if [ "$$result_code" -eq 0 ]; then \
		found=$$(sed -n 's/^.*"executable":"\([^"]*\/e2e-[0-9a-f]*\)".*/\1/p' "$$output"); \
		if [ "$$(printf '%s\n' "$$found" | grep -c .)" -eq 1 ]; then printf '%s\n' "$$found"; \
		else echo "the native e2e build named no single e2e-<hash> executable: $$found" >&2; result_code=1; fi; \
	fi; \
	rm -f "$$output"; exit "$$result_code")
endef
# $(1) = a directory. Builds the macOS e2e test binary and puts it and the
# native dylib into $(1), afresh, since the binary opens `libd3d9.dylib` from
# beside itself. A failed build leaves $(1) as it was.
define NATIVE_E2E_INTO
$(call E2E_EXES_ASSIGN,$(NATIVE_E2E_EXE)); rm -rf '$(1)' && mkdir -p '$(1)' && cp -c $$exes '$(1)/' && cp -c '$(NATIVE_D3D_DYLIB)' '$(1)/libd3d9.dylib'
endef
E2E_EXES_i686    = $(if $(STAGE),$(STAGE)/tests/i686/*.exe,$(call E2E_EXES,$(PE_i386)))
E2E_EXES_x86_64  = $(if $(STAGE),$(STAGE)/tests/x86_64/*.exe,$(call E2E_EXES,$(PE_x64)))
E2E_EXES_aarch64 = $(if $(STAGE),$(STAGE)/tests/aarch64/*.exe,$(call E2E_EXES,$(PE_arm64)))

# An example of the end-to-end test crate, such as the visible probes
# `windows/tests/COVERAGE.md` describes, built for the PE target
# EXAMPLE_TARGET (i686 by default) in the dev profile, with the compilers and
# the CRT every PE build takes (PE_CC above). EXAMPLE names it; the program
# lands in `windows/target/<target>/debug/examples/`.
EXAMPLE_TARGET ?= $(PE_i386)
e2e-example:
	[ -n '$(EXAMPLE)' ] || { echo "make e2e-example: EXAMPLE names the example of windows/tests/examples to build" >&2; exit 2; }
	$(WINE_SDK_REQUIRE)
	$(LLVM_MINGW_REQUIRE)
	cd windows && cargo +$(RUST_STABLE) build -p mtld3d-tests --target $(EXAMPLE_TARGET) --example $(EXAMPLE)

# From a build here the runner is built and run through cargo, from its own
# workspace so its `.cargo/config.toml` applies; from a stage it is the staged
# arm64 binary (compare `CONFORMANCE_BIN`).
E2E_RUNNER_DIR := $(if $(STAGE),.,unix)
E2E_RUNNER     := $(if $(STAGE),$(STAGE)/e2e/arm64/mtld3d-e2e,cargo +$(RUST_STABLE) run --profile $(PROFILE) -p mtld3d-e2e --)
# Builds that runner without running it, in its directory; nothing to build from a stage.
E2E_RUNNER_BUILD := $(if $(STAGE),true,cargo +$(RUST_STABLE) build --profile $(PROFILE) -p mtld3d-e2e)

test-e2e-i686: install-windows-i686 install-unix-arm64
	$(MAKE) configure-test-prefix
	$(call E2E_EXES_ASSIGN,$(E2E_EXES_i686)); cd $(E2E_RUNNER_DIR) && $(MTLD3D_TEST_ENV) \
		$(E2E_RUNNER) --wine $(WINE_LOADER) $(E2E_FLAGS) -- $$exes

# A stage carries the x64 test binaries, so only a build here checks for the
# target they are built for.
test-e2e-x86_64: install-windows-arm64x install-unix-arm64
	$(if $(STAGE),,$(call ARM64X_REQUIRE_TARGETS,$(PE_x64)))
	$(MAKE) configure-test-prefix
	$(call E2E_EXES_ASSIGN,$(E2E_EXES_x86_64)); cd $(E2E_RUNNER_DIR) && $(MTLD3D_TEST_ENV) \
		$(E2E_RUNNER) --wine $(WINE_LOADER) $(E2E_FLAGS) -- $$exes

# The legs that cannot share WINE_SDK's tree run in a tree of their own: `sdk`,
# a clone of WINE_SDK made afresh for the run (the Makefile's `clone_tree`, an
# APFS clone) with its record beside it, into which the leg installs what it
# tests (LEG_INSTALL, above), and `prefix`, a prefix created afresh after that
# install, since a prefix only holds the markers for the builtins that were
# installed when it was made. So no two layouts see each other's DLLs, and none
# writes into WINE_SDK itself. `test-e2e-arm64` takes
# `.wine-isolated/leg-arm64`; `bench-ab` takes the whole `.wine-isolated` of
# this checkout for the one tree both its legs run in, which the run takes
# down first. The prefix is booted and configured by `configure-test-prefix`
# like every other leg's; its persistent server is stopped when the leg ends,
# since the next run makes a new tree anyway.
# The trees sit in a checkout's `.wine-isolated`, with or without ISOLATED=1,
# so `make clean-isolated` takes them down.
leg_root = $(ISOLATED_ROOT)/leg-$(1)
# A sub-make named through a variable, so that `make -n` prints it rather than
# running it: a line that names `$(MAKE)` itself runs even under `-n`, and these
# delete a tree and boot Wine.
LEG_SUBMAKE = $(MAKE)
# $(1) = the tree, holding `sdk` and `prefix`; $(2) = the shell commands that
# install into its `sdk` (a LEG_INSTALL of `$(1)/sdk`). Takes down what an
# earlier run left, clones WINE_SDK, installs into the clone, boots the prefix
# and configures it. The boot's output goes to a file beside the prefix and is
# shown when it fails. A make naming a goal that runs it refuses a
# WINE_SDK before Mach9 v0.8.0 before this starts (WINE_MODESET_GOALS).
define LEG_TREE_SETUP
$(WINE_SDK_REQUIRE) ; \
root='$(1)' ; \
[ ! -x "$$root/sdk/bin/wineserver" ] || [ ! -d "$$root/prefix" ] || WINEPREFIX="$$root/prefix" "$$root/sdk/bin/wineserver" -k >/dev/null 2>&1 ; \
rm -rf "$$root" && $(call clone_tree,$(WINE_SDK),$$root/sdk) && printf '%s\n' '$(WINE_SDK_IDENTITY)' > "$$root/sdk.source" || exit ; \
$(2) ; \
WINEPREFIX="$$root/prefix" "$$root/sdk/bin/wine" wineboot </dev/null >"$$root/wineboot.log" 2>&1 && \
	WINEPREFIX="$$root/prefix" "$$root/sdk/bin/wineserver" -w || { echo "wine wineboot in $$root/prefix failed:" >&2; cat "$$root/wineboot.log" >&2; exit 1; } ; \
$(LEG_SUBMAKE) ISOLATED= WINE_LOADER="$$root/sdk/bin/wine" WINE_SERVER="$$root/sdk/bin/wineserver" WINE_INSTALL_DIR= WINEPREFIX="$$root/prefix" configure-test-prefix || \
	{ status=$$? ; WINEPREFIX="$$root/prefix" "$$root/sdk/bin/wineserver" -k >/dev/null 2>&1 ; exit $$status ; }
endef
# $(1) = the tree. Ends the persistent server of its prefix, keeping the status
# of the step before it.
define LEG_STOP
status=$$? ; WINEPREFIX='$(1)/prefix' '$(1)/sdk/bin/wineserver' -k >/dev/null 2>&1 ; exit $$status
endef

# The native ARM64 leg: the aarch64 test binaries, native
# ARM64 processes, against the ARM64 half of the ARM64X build, which the
# arm64 Wine's compatdb gives them from arm64-11.19-2 on. It installs the
# same build `test-e2e-x86_64` does, but in a tree of its own with a prefix
# booted after that install, because a native ARM64 process loads a builtin
# only behind a hybrid placeholder in the prefix's `system32`: a prefix made
# before the install stamped hybrid ones keeps the AMD64 copies it took then,
# which an x64 process accepts and an ARM64 one refuses, and the shared test
# prefix is such a one. The harness checks that `mtld3d.dll` came in with
# `Direct3DCreate9`, so a process given another d3d9 fails rather than
# testing it.
ARM64_LEG := $(call leg_root,arm64)
test-e2e-arm64: $(if $(STAGE),,windows-i686 windows-arm64x unix-arm64)
	$(call LEG_TREE_SETUP,$(ARM64_LEG),$(call LEG_INSTALL,$(ARM64_LEG)/sdk,$(OUT_i386),$(OUT_arm64x),$(OUT_unix_arm64)))
	$(call E2E_EXES_ASSIGN,$(E2E_EXES_aarch64)); cd $(E2E_RUNNER_DIR) && WINEPREFIX='$(ARM64_LEG)/prefix' $(MTLD3D_TEST_ENV) \
		$(E2E_RUNNER) --wine '$(ARM64_LEG)/sdk/bin/wine' $(E2E_FLAGS) -- $$exes; \
		$(call LEG_STOP,$(ARM64_LEG))

# The native leg: the macOS e2e test binary against the native `libd3d9.dylib`
# beside it, no Wine. It installs nothing, so ISOLATED changes nothing it
# runs, and of the Wine variables this file exports to every recipe it reads
# none. From a build here the binary and the dylib are cloned into one
# directory of their own; from a stage they are the staged `native-d3d/`. The
# suite's configuration is the Wine legs' with `log.dir` as a host path, and
# the flags are theirs too, JOBS included: the native suite runs at 2 and 4
# threads as it does at 1. NATIVE_E2E_KNOWN_FAILURES holds the leg's known
# failures and the rule for them.
NATIVE_E2E_KNOWN_FAILURES := $(CURDIR)/windows/tests/known-failures/native-d3d.txt
NATIVE_E2E_DIR = $(if $(STAGE),$(STAGE)/native-d3d,$(CURDIR)/windows/target/native/e2e-leg)
test-e2e-native-d3d: $(if $(STAGE),,native-d3d)
	$(if $(STAGE),,$(call NATIVE_E2E_INTO,$(NATIVE_E2E_DIR)))
	cd $(E2E_RUNNER_DIR) && $(MTLD3D_TEST_ENV_NATIVE) \
		$(E2E_RUNNER) --native --known-failures '$(NATIVE_E2E_KNOWN_FAILURES)' $(E2E_FLAGS) -- '$(NATIVE_E2E_DIR)'/e2e-*

# d3d9 conformance (NOT part of `make test`): run Wine's upstream d3d9 test exe
# against our installed builtin d3d9.dll, then diff per-site failure counts
# against the checked-in baseline. Many subtests fail by design, see
# unix/conformance/CONFORMANCE.md. The test exes are those under WINE_TESTS
# ($(D3D9_TEST_*) above), by default the pinned release's, which `wine-tests`
# fetches; the runner takes them as paths and finds its baseline.txt in the
# crate dir.
#
# Two legs, like the e2e suite's in `make test`: `i686`, the i386 binary
# against the i686 build, and `x86_64`, the x86_64 binary against the ARM64X
# build. One leg per runner process, so the two gates are independent jobs,
# each recording under its leg's name as the `--arch` label. Every leg runs
# the same four d3d9 subtests; the i686 leg runs `d3d8_test.exe`'s three
# beside them (`--exe8`), as `d3d8.dll` is built for i686 alone.
# From a build here the runner is built and run through cargo; from a stage it
# is the staged arm64 binary. The assets directory is named
# explicitly either way: the runner's compiled-in default is the crate path on
# the machine that built it. The wineserver of the same Wine is named too: a
# subtest killed at its budget is sampled, and a subtest parked waiting for a
# server reply shows nothing of the server on its own stacks, so the server
# that serves this prefix is sampled beside it.
CONFORMANCE_BIN = $(if $(STAGE),$(STAGE)/conformance/arm64/mtld3d-conformance,cd unix && cargo +$(RUST_STABLE) run --profile $(PROFILE) -p mtld3d-conformance --)
CONFORMANCE_RUN = $(CONFORMANCE_BIN) --wine $(WINE_LOADER) --wineserver $(WINE_SERVER) \
	--assets $(CURDIR)/unix/conformance $(call tests_version_arg,$(WINE_TESTS_VERSION)) \
	--tests-release '$(WINE_RELEASE)'

# $(1) = the leg (i686 or x86_64), $(2) = extra runner args. Checks
# the exe up front so a bundle that predates the published test binaries says
# so, rather than failing four times inside the runner.
# LOG=<filter> is the RUST_LOG the test processes run under (the runner's
# default is `off`: the counts are the measurement). With
# MTLD3D_CONFORMANCE_RAW_DIR set, each process's log file lands in a directory
# beside its raw output, so LOG=debug there keeps what the layer did before a
# process ended without its summary, and the samples the runner takes of a
# process it kills at its budget, and of the wineserver of its prefix, land
# beside them.
# SHADER_LANGUAGE=<msl|air> is the language the subtests build their shaders in
# (the runner's `--shader-language`). The run compares with the entries of its
# leg, whatever the language; `conformance-baseline*` refuses it.
define conformance_leg
	$(MAKE) configure-test-prefix
	test -f $(D3D9_TEST_$(1)) || { echo "$(D3D9_TEST_$(1)) is missing: the conformance legs run the d3d9 test binaries under WINE_TESTS=$(WINE_TESTS), the lib/wine/tests of wine-build's arm64 Wine release" >&2; exit 2; }
	$(if $(D3D8_TEST_$(1)),test -f $(D3D8_TEST_$(1)) || { echo "$(D3D8_TEST_$(1)) is missing: the i686 conformance leg runs the d3d8 test binary under WINE_TESTS=$(WINE_TESTS)" >&2; exit 2; })
	$(CONFORMANCE_RUN) --arch $(1) --exe $(D3D9_TEST_$(1)) $(if $(D3D8_TEST_$(1)),--exe8 $(D3D8_TEST_$(1))) $(2) $(if $(SHADER_LANGUAGE),--shader-language $(SHADER_LANGUAGE)) $(if $(LOG),--log $(LOG))
endef

# Fetch the tree of WINE_RELEASE (WINE_RELEASE_FETCH), whose `lib/wine/tests`
# the conformance legs run, and under ISOLATED=1 clone those tests into the
# isolated root; with them in place it does nothing and prints nothing.
wine-tests:
	$(WINE_RELEASE_FETCH)
	$(if $(filter 1,$(ISOLATED)),clone='$(WINE_TESTS_PINNED)' ; \
		$(call wine_tests_complete,"$$clone") || { rm -rf "$$clone" "$$clone.new" && \
		$(call clone_tree,'$(WINE_RELEASE_TREE)/lib/wine/tests',"$$clone.new") && mv "$$clone.new" "$$clone" ; })

conformance: conformance-i686 conformance-x86_64

conformance-i686: install-windows-i686 install-unix-arm64 $(WINE_TESTS_FETCH)
	$(call conformance_leg,i686)

conformance-x86_64: install-windows-arm64x install-unix-arm64 $(WINE_TESTS_FETCH)
	$(call conformance_leg,x86_64)

# The same binary at `render.scale = 0.75`, the scaled leg CI runs for one
# arch; both legs exist as local tools and both record in the baseline.
conformance-scale: conformance-scale-i686 conformance-scale-x86_64

conformance-scale-i686: install-windows-i686 install-unix-arm64 $(WINE_TESTS_FETCH)
	$(call conformance_leg,i686,--variant scale)

conformance-scale-x86_64: install-windows-arm64x install-unix-arm64 $(WINE_TESTS_FETCH)
	$(call conformance_leg,x86_64,--variant scale)

# Re-record the baseline. All four legs write the same baseline.txt (each
# replacing only its own entries), so they must run in sequence: hence
# recursive make in the recipe rather than prerequisites, which `-j` could
# interleave.
conformance-baseline:
	$(MAKE) conformance-baseline-i686
	$(MAKE) conformance-baseline-x86_64
	$(MAKE) conformance-baseline-scale-i686
	$(MAKE) conformance-baseline-scale-x86_64

conformance-baseline-i686: install-windows-i686 install-unix-arm64 $(WINE_TESTS_FETCH)
	$(call conformance_leg,i686,--update-baseline)

conformance-baseline-x86_64: install-windows-arm64x install-unix-arm64 $(WINE_TESTS_FETCH)
	$(call conformance_leg,x86_64,--update-baseline)

conformance-baseline-scale-i686: install-windows-i686 install-unix-arm64 $(WINE_TESTS_FETCH)
	$(call conformance_leg,i686,--variant scale --update-baseline)

conformance-baseline-scale-x86_64: install-windows-arm64x install-unix-arm64 $(WINE_TESTS_FETCH)
	$(call conformance_leg,x86_64,--variant scale --update-baseline)

# Flap characterization: run ONE subtest REPEAT times and print a per-site flap
# report (which sites fire deterministically vs flutter run-to-run), the
# evidence for tagging a site `flaky` in CONFORMANCE.md, and the way to make a
# subtest that dies one run in a few die in one sitting. Tune with ONLY (device|
# visual|stateblock|d3d9ex), ARCH (the leg, i686 or x86_64), REPEAT
# (default 20), VARIANT (native|scale, the `scale` legs' render scale) and
# LOG (see above).
# With MTLD3D_CONFORMANCE_RAW_DIR set, every run keeps its own raw output,
# `<leg>-<subtest>-<n>.log`, and its process's log file beside it. ARCH is
# also the leg `make bench` and `make bench-ab` measure (below).
# LEG_BUILD_<leg> is the PE build a leg's test binary loads: the i686 binary
# the i686 build, the x86_64 binary the ARM64X build.
ONLY ?= device
ARCH ?= i686
REPEAT ?= 20
VARIANT ?= native
LEG_BUILD_i686   := i686
LEG_BUILD_x86_64 := arm64x
ifneq ($(filter conformance-isolate,$(MAKECMDGOALS)),)
ifeq ($(filter i686 x86_64,$(ARCH)),)
$(error ARCH=$(ARCH): `make conformance-isolate` runs a leg of its own, ARCH=i686 or ARCH=x86_64)
endif
endif
conformance-isolate: install-windows-$(LEG_BUILD_$(ARCH)) install-unix-arm64 $(WINE_TESTS_FETCH)
	$(call conformance_leg,$(ARCH),--only $(ONLY) --repeat $(REPEAT) --variant $(VARIANT))

# The synthetic benchmarks (NOT part of `make test`), the `#[ignore]`d tests of
# `windows/tests/tests/e2e/bench_*.rs` (`windows/tests/COVERAGE.md` has a row
# for each file): frames shaped like World of Warcraft 1.12's and 3.3.5a's busy
# frames (`wow_112_busy_frame`, `wow_335a_busy_frame`), frames that each meet
# pixel shaders never seen before with the shader cache off, an EVENT-query
# throttle under the `wow` profile's query keys and under the D3D9 defaults
# (`query_poll_wow`, `query_poll_spec`), the API thread's cost of one call
# of each kind (`api_call_cost`), buffer locks and texture streaming at a
# game's rates (`dynamic_buffer_churn`, `texture_streaming`), a render target
# read back every frame and locked two frames later (`readback_every_frame`),
# and fresh processes from launch to their first frame on a populated shader
# cache (`cold_start`). They are `#[ignore]`d tests of the e2e
# binary, so the suite reports them ignored; this runs them alone, one at a
# time in one process, through the runner's `--ignored`, against one build
# installed into WINE_SDK the way `make test` installs it: ARCH=i686 (the
# default, the arch the game ships) runs the i686 binary against the i686
# build, ARCH=x86_64 the x86_64 binary against the ARM64X build. They measure
# and never assert on a time, so a run is red only when a device call fails.
#
# The layer and the benchmark binary are built with the production profile,
# the one that ships, since `release` compiles in debug assertions whose
# checks cost the encoder more than the frame does; PROD=0 measures `release`
# instead, and each report states the profile and whether debug assertions
# were on. The Metal validation layer and HUD are off: both cost frame time
# and neither is under test. MTL_CAPTURE_ENABLED is unset for the same
# reason, here and in `bench-ab`: Metal's capture layer
# sits under every Metal call (docs/ARCHITECTURE.md gives its measured cost
# beside the Ctrl+Shift+P capture). FEX_DYNAMICL1CACHE=0 fixes FEX's
# per-thread L1 lookup table at its largest size, here and in the processes
# `bench-ab` starts (CONTRIBUTING.md, Benchmarks). The configuration is the
# suite's without the Main Thread Checker, then
# BENCH_CONFIG='key=value;key=value', appended last the way SCALE is, so its
# entries win over the ones before it
# (the stutter benchmark's own `shaderCache.enable=false` still wins over
# them). PERF=1 builds the layer with its perf summary. Each benchmark writes
# `bench-<name>.txt` into LOG_DIR (default `.codex/evidence/bench`), beside
# the layer's log that a PERF=1 build's summary rows are copied from, and
# `bench-<name>.metrics` next to it, the same numbers plus the build's
# identity, its address-space samples, a scene's per-pass shape and, from a
# PERF=1 build, the counters of the layer's `perf-kv` lines as `perf.*`, one
# record per line for a program comparing two builds (`bench.rs` documents
# the format). A run first deletes both kinds of file left by the one
# before, prints the reports at the end and says where the metrics files
# are. FILTER='<patterns>' narrows the run as it does for `make test`, e.g.
# `FILTER=stutter`.
#
# BENCH_CORPUS='<path> <path>' names real shader caches (`mtld3d_shaders.bin`)
# for the benchmarks that read them: `cold_start` under `make bench` and the
# host emitter under `make bench-host` and `make bench-ab`, which name a corpus
# the same way. Its name is the name of the directory its file sits in, the
# path resolved first (a relative one against this checkout, so a bare file
# name is named after the checkout's directory, and `~` is not expanded), with
# every character other than an ASCII letter or digit turned into `_`. Each
# target copies the caches into a `corpus` directory of its own output, one
# `<name>/mtld3d_shaders.bin` apiece, and the benchmark takes the name from
# that directory; the directory is emptied first, so a run without BENCH_CORPUS
# measures none. Paths may not contain spaces. Two paths of one name, or a
# file at the filesystem root, stop the run before it builds.
BENCH_DIR := $(or $(LOG_DIR),$(CURDIR)/.codex/evidence/bench)
bench_corpus_name = $(shell printf '%s' '$(notdir $(patsubst %/,%,$(dir $(abspath $(1)))))' | tr -c 'A-Za-z0-9' '_')
BENCH_CORPUS_NAMES := $(foreach f,$(BENCH_CORPUS),$(call bench_corpus_name,$(f)))
BENCH_CORPUS_DUPLICATES := $(strip $(foreach n,$(sort $(BENCH_CORPUS_NAMES)),$(if $(filter-out 1,$(words $(filter $(n),$(BENCH_CORPUS_NAMES)))),$(n))))
ifneq ($(filter bench bench-host bench-ab,$(MAKECMDGOALS)),)
ifneq ($(words $(BENCH_CORPUS)),$(words $(BENCH_CORPUS_NAMES)))
$(error BENCH_CORPUS: a file at the filesystem root has no directory to name its corpus after)
endif
ifneq ($(BENCH_CORPUS_DUPLICATES),)
$(error BENCH_CORPUS: each corpus is named after its directory, and more than one path is named: $(BENCH_CORPUS_DUPLICATES))
endif
endif
# The staged copy of the corpus at path $(2) under the output directory $(1).
bench_corpus_copy = $(1)/corpus/$(call bench_corpus_name,$(2))/mtld3d_shaders.bin
# Empty $(1)/corpus and copy every BENCH_CORPUS entry into it.
bench_stage_corpus = rm -rf '$(1)/corpus'$(foreach f,$(BENCH_CORPUS), && mkdir -p '$(dir $(call bench_corpus_copy,$(1),$(f)))' && cp '$(abspath $(f))' '$(call bench_corpus_copy,$(1),$(f))')
# How long a benchmark process may print nothing before the runner kills it
# as hung. It bounds silence, not a process: `make bench` and a `make bench-ab`
# round run every benchmark in one process, and each benchmark prints a line
# where its measured frames start and another when it reports, so a round of
# many benchmarks is bounded per benchmark and never by their sum.
BENCH_TIMEOUT ?= 300
# The benchmark binaries are built with the layer's own profile, so cargo
# leaves that profile's `d3d9.dll` and `mtld3d.dll` beside them in `deps/`,
# unmarked. An arm64 Wine loads the application directory's copies first, and
# a `mtld3d.dll` loaded as a native DLL has no unix half, while naming the
# builtins in WINEDLLOVERRIDES makes it search the builtin directory of the
# copy's own arch, which for the ARM64X build is the wrong one. So every
# benchmark runs a copy of the binary in a directory that holds nothing else
# (BENCH_SUITE_COPY, after BENCH_SUITE_ASSIGN), and each leg loads the
# builtins its tree carries. The directory is named `<profile>/deps` like
# cargo's, since the benchmark reads its profile from that path.
define BENCH_SUITE_COPY
bin='$(ISOLATED_ROOT)/bench-bin/$(PROFILE)/deps' && rm -rf '$(ISOLATED_ROOT)/bench-bin' && mkdir -p "$$bin" && cp -c "$$suite" "$$bin/" && \
	suite="$$bin/$$(basename "$$suite")"
endef
# ARCH is the leg `make bench` and `make bench-ab` measure, named after the
# arch of its benchmark binary, and LEG_BUILD_$(ARCH) the build that binary
# loads: the ARM64X build for x86_64.
ifneq ($(filter bench bench-ab,$(MAKECMDGOALS)),)
ifeq ($(filter i686 x86_64,$(ARCH)),)
$(error ARCH=$(ARCH): a benchmark runs the i686 binary against the i686 build (ARCH=i686) or the x86_64 binary against the ARM64X build (ARCH=x86_64))
endif
endif
BENCH_TARGET := $(if $(filter x86_64,$(ARCH)),$(PE_x64),$(PE_i386))
BENCH_EXES = $(if $(STAGE),$(STAGE)/tests/$(ARCH)/*.exe,$(call E2E_EXES,$(BENCH_TARGET),--profile $(PROFILE)))
BENCH_CONF := shaderCache.enable=false;color.hdr.enable=false
MTLD3D_CONF_BENCH := $(BENCH_CONF);log.dir=Z:$(BENCH_DIR)$(if $(BENCH_CONFIG),;$(BENCH_CONFIG))
# Builds the benchmark binaries and names the one that carries the benchmarks,
# the one-process suite, in the shell variable `suite`.
define BENCH_SUITE_ASSIGN
$(call E2E_EXES_ASSIGN,$(BENCH_EXES)); suite=; \
	for exe in $$exes; do case $$exe in */e2e-*.exe|*/e2e.exe) suite=$$exe;; esac; done; \
	[ -n "$$suite" ] || { echo "no e2e test binary among: $$exes" >&2; exit 2; }
endef
bench: install-windows-$(LEG_BUILD_$(ARCH)) install-unix-arm64
	$(MAKE) configure-test-prefix
	mkdir -p '$(BENCH_DIR)' && rm -f '$(BENCH_DIR)'/bench-*.txt '$(BENCH_DIR)'/bench-*.metrics
	$(call bench_stage_corpus,$(BENCH_DIR))
	$(BENCH_SUITE_ASSIGN); \
	$(BENCH_SUITE_COPY) && cd $(E2E_RUNNER_DIR) && unset MTL_CAPTURE_ENABLED && MTLD3D_CONFIG='$(MTLD3D_CONF_BENCH)' WINEDEBUG= MTL_DEBUG_LAYER=0 MTL_HUD_ENABLED=0 \
		RUST_LOG=info FEX_DYNAMICL1CACHE=0 \
		$(E2E_RUNNER) --wine $(WINE_LOADER) --jobs 1 --timeout $(BENCH_TIMEOUT) --ignored \
		$(if $(FILTER),--filter '$(FILTER)') --log-dir '$(BENCH_DIR)' -- $$suite
	if ls '$(BENCH_DIR)'/bench-*.txt >/dev/null 2>&1; then cat '$(BENCH_DIR)'/bench-*.txt; \
		echo "make bench: metrics in:"; ls -1 '$(BENCH_DIR)'/bench-*.metrics 2>/dev/null || echo "  none"; \
	else echo "make bench: no benchmark ran; FILTER='$(FILTER)' matches none of them"; fi

# `make bench-ab BASE=<ref>` measures a change: the same benchmarks against
# two builds of the layer, BASE and this checkout, interleaved, and then a
# verdict per metric. RUNS (default 5) is how many rounds each benchmark gets,
# a round being one run of either build back to back, the one that goes first
# alternating, and each build's run one process running every benchmark in
# libtest's order, the same in both. One more round of both builds runs
# before the first, into `<leg>/warmup/`, and is not judged: the run's first
# benchmark process reads faster than the later ones.
# BENCH_SET picks the benchmarks: `wow` (the default) the ones that stand for
# the game this layer serves first, `full` every benchmark, and anything else
# a space-separated list of test-name filters, each selecting the benchmarks
# whose test path contains it (BENCH_SET=dynamic_buffer_churn rechecks one),
# the words mixing freely (`wow cold_start`); a name the checkout does not
# carry yet is skipped with a note. The host emitter benchmark runs with a
# named set or a filter that is part of `host::emit_corpus`, not with a
# subset of the end-to-end ones. ACCEPT=a,b names the
# exact metrics (draw counts and the like, which the workload fixes) whose
# change is expected, and BENCH_CONFIG is appended to both legs' configuration
# as it is for `make bench`. BASE=HEAD is an A/A run, the way to see how much
# the machine moves the numbers by itself, and with uncommitted changes it
# compares them against the commit they sit on.
#
# ARCH picks the build both legs measure, as for `make bench`: i686 (the
# default) or x86_64. Both legs build PROD=1 PERF=1: BASE in a detached
# worktree under the main checkout's `.codex/worktrees`, kept for the next run
# and removed by `make clean-bench-ab`, and this checkout where it is. Both
# then run in one tree, the `.wine-isolated` of this checkout, with one
# prefix and so one wineserver (BENCH_TREE_SETUP): a wineserver per leg holds
# an offset of its own through every round of a run, which failed A/A runs of
# one commit (CONTRIBUTING.md, Benchmarks). The tree is set up the way
# `test-e2e-arm64` sets up its own (LEG_TREE_SETUP): taken down, cloned again
# from WINE_SDK on every run, with a prefix created afresh and configured by
# this checkout's `configure-test-prefix`. Its own mtld3d subtree holds no
# layer; each leg's build goes into a directory of its own under the tree's
# `layers`, which the runner gives that leg's processes as WINEDLLPATH, and a
# process without it finds no `d3d9.dll`. So a Wine rebuilt since the last
# run, an older BASE's install or prefix settings, or a test run in this
# checkout's prefix cannot make the legs differ in more than the layer; the
# runner checks that both run one Wine before it starts, and the report names
# it. The clone costs about a second; what costs is the prefix's first boot.
# The two legs build at the same time, the base's output going to
# `build-base.log` in the run's directory, and the tree is set up while the
# benchmark binary and the runner build, its output going to `configure.log`
# there and shown when it fails. The persistent wineserver of the prefix is
# stopped when the run ends, however it ends. The candidate's benchmark
# binary drives both legs: it links `d3d9` by name and nothing of the
# layer's, so the workload is the same on either side. Every run checks
# that the layer it loaded carries its leg's `git describe` stamp, computed
# here the way `unix/shared/build.rs` stamps it, and that the two legs loaded
# one image of a binary exactly when their directories hold one file of it.
# The two legs must also load two different `d3d9.dll` images, except in a
# true A/A run (BASE is HEAD and the tree is clean), where a deterministic
# build may give both the same one.
#
# The runs, their layer logs and the report go to a directory of their own,
# `<base>-vs-<candidate>-<time>` under LOG_DIR (default
# `.codex/evidence/bench-ab` in the main checkout, so the results outlive the
# worktree that made them). After its timed rounds every benchmark whose
# metrics declare `shape` lines runs once more per leg with the pass trace on
# (the rest of the layer at warn but for the lines that name its build and
# the perf windows, `shape.rs` has the filter), untimed and stopped once its
# log holds the steady submissions, into
# `<leg>/shape/`, and the report compares the passes and load/store decisions
# of its steady submission between the legs; a difference fails the run
# unless ACCEPT names `shape` or `shape:<bench>`. When the run fails by
# regressed rows alone, the tree is set up afresh and the benchmarks that
# hold them run again into `confirm/` of the run's directory: a regressed row
# counts only when that confirmation run regresses it too (CONTRIBUTING.md,
# Benchmarks), and `report.txt` ends with which rows it confirmed and which
# it dropped. Exit 1 is a confirmed regression, a changed exact count or a
# shape change, 2 a run or a directory that cannot be trusted. `make
# bench-compare AB_DIR=<that directory>` judges it again, shapes and a
# confirmation run included, with another ACCEPT for instance, into a report
# of its own (`report-compare-<time>.txt`) beside the one the run wrote.
#
# The host emitter benchmark (`make bench-host`) runs in rounds of its own,
# the first benchmark processes of the run, before the end-to-end benchmarks
# and whatever BENCH_SET names (only their short `--list` under Wine comes
# before it), so that no benchmark's Wine process is still exiting while it
# times host code. It is host
# code, so each leg builds and runs its own tree's `emit_corpus` with the
# leg's profile, and BENCH_CORPUS names the shader caches both legs read
# (none: the synthetic corpora alone); the same staged copies are linked into
# every end-to-end run's directory, so `cold_start` measures them as it does
# under `make bench`. A BASE whose Makefile has no
# `bench-host-build` predates the benchmark, and then neither leg runs it.
#
# Nothing else may run on the machine meanwhile, tests, builds and games
# included: the verdicts are only as good as the quiet of the machine.
RUNS ?= 5
# Optional seconds to wait for three quiet machine samples before every timed
# process. Zero keeps advisory sampling; a timeout ends the run without a verdict.
BENCH_WAIT_IDLE ?= 0
BENCH_SET ?= wow
BENCH_SET_wow := wow_112_busy_frame wow_335a_busy_frame query_poll_wow query_poll_spec api_call_cost \
	dynamic_buffer_churn texture_streaming
BENCH_SET_full :=
# The runner's --bench filters for BENCH_SET, each word on its own: a set's
# name stands for its list and any other word for itself, and `full` anywhere
# means every benchmark, so no filter at all.
BENCH_FILTER_WORDS = $(strip $(foreach w,$(BENCH_SET),$(if $(filter wow full,$(w)),$(BENCH_SET_$(w)),$(w))))
BENCH_FILTERS = $(if $(filter full,$(BENCH_SET)),,--bench '$(BENCH_FILTER_WORDS)')
# Whether BENCH_SET asks for the host emitter benchmark: a named set does, and
# so does a filter that selects it the way filters select test paths, by
# being part of its id `host::emit_corpus` (`host`, `emit`); a subset of
# end-to-end benchmarks does not.
BENCH_HOST_WANTED = $(strip $(filter wow full,$(BENCH_SET))$(foreach w,$(BENCH_SET),$(findstring $(w),host::emit_corpus)))
BENCH_CHECKOUT = $(patsubst %/,%,$(dir $(shell git rev-parse --path-format=absolute --git-common-dir)))
BENCH_AB_ROOT = $(abspath $(or $(LOG_DIR),$(BENCH_CHECKOUT)/.codex/evidence/bench-ab))
# Where `make clock-measure` and `make clock-measure-ab` put their runs (below).
CLOCK_ROOT = $(abspath $(or $(LOG_DIR),$(BENCH_CHECKOUT)/.codex/evidence/clock-measure))
BENCH_CONF_AB := $(BENCH_CONF)$(if $(BENCH_CONFIG),;$(BENCH_CONFIG))
# The variables each leg's build sub-make is given. A BASE whose Makefile
# predates WINE_SDK as the one Wine builds against the Wine its own variables
# name, so it is given those as well, all naming WINE_SDK: a BASE of the
# two-Wine layout takes the arm64 Wine as WINE_ARM64, with EC=1 for its ARM64X
# build; one older still reads WINE_SDK as the x86 builds' Wine and
# WINE_SDK_ARM64X as the ARM64X build's. A BASE that reads WINE_SDK alone
# (BENCH_BASE_ONE_WINE, below), and the candidate, which is this Makefile,
# refuse them and get none. A BASE whose winebuild calls name no target (`-b`)
# cannot build against an arm64 winebuild at all.
BENCH_OLD_LAYOUT = WINE_ARM64='$(WINE_SDK)' WINE_SDK_ARM64X='$(WINE_SDK)' EC=1
BENCH_LEG_MAKE = PROD=1 PERF=1 WINE_SDK='$(WINE_SDK)'
BENCH_BASE_MAKE = $(BENCH_LEG_MAKE)$(if $(BENCH_BASE_ONE_WINE),, $(BENCH_OLD_LAYOUT))
# `make` for the sub-makes that run beside each other in one bench-ab recipe
# line. A line that names `$(MAKE)` itself runs even under `make -n`, and these
# lines also build the benchmark binary and boot the prefix, which a dry run
# must only print.
BENCH_SUBMAKE = $(MAKE)
# What each leg's sub-make builds: the i686 build, which LEG_INSTALL always
# installs, the ARM64X build when ARCH names it, the `mtld3d.so` WINE_SDK
# loads, and its host emitter benchmark when BASE has one.
BENCH_LEG_BUILD = windows-i686 $(if $(filter x86_64,$(ARCH)),windows-arm64x) unix-arm64 $(if $(BENCH_HOST_RUN),bench-host-build)
# Says, in a recipe's shell, that the step $(2) failed when the status $(1) is
# not zero, and shows the end of its log $(3) in the run's directory.
bench_leg_failed = [ $(1) -eq 0 ] || { echo "make $(AB_GOAL): the $(2) failed; the end of $(BENCH_AB_OUT)/$(3):" >&2; tail -n 40 '$(BENCH_AB_OUT)/$(3)' >&2; }
# The layer directory of the leg $(1), `base` or `cand`, in the one tree.
bench_layers = $(ISOLATED_ROOT)/layers/$(1)
# $(1) = a Wine root. Takes the layer out of its mtld3d trees and leaves the
# markers in the default directories, so a process finds the layer only in
# the directory its WINEDLLPATH names, and none without one.
define BENCH_TREE_STRIP
tree="$(call MTLD3D_TREE,$(1))" ; \
for arch in i386-windows aarch64-windows; do \
	rm -f "$$tree/$$arch/d3d9.dll" "$$tree/$$arch/mtld3d.dll" "$$tree/$$arch/d3d9.pdb" "$$tree/$$arch/mtld3d.pdb" \
		"$$tree/$$arch/d3d8.dll" "$$tree/$$arch/d3d8.pdb" ; \
done ; \
rm -f "$(call D3D8_TREE,$(1))/i386-windows/d3d8.dll" "$(call D3D8_TREE,$(1))/i386-windows/d3d8.pdb" ; \
rm -rf "$$tree/$(UNIX_WINEDIR_arm64)/mtld3d.so" "$$tree/$(UNIX_WINEDIR_arm64)/mtld3d.so.dSYM"
endef
# $(1) = a leg's layer directory, $(2) = the checkout whose production outputs
# go into it. Lays the build out the way the Wine's mtld3d tree holds it: the
# i686 pair in `i386-windows`, the ARM64X pair in `aarch64-windows` when ARCH
# names it, each `d3d9.dll` with Wine's builtin signature as PE_PAIR_INSTALL
# gives it, and the `mtld3d.so` with its `.dSYM` in `aarch64-unix`, as
# UNIX_INSTALL installs them.
define BENCH_LAYER_DIR
mkdir -p '$(1)/i386-windows' '$(1)/$(UNIX_WINEDIR_arm64)' || exit ; \
cp -c $(foreach f,d3d9.dll d3d9.pdb mtld3d.dll mtld3d.pdb,'$(2)/windows/target/$(PE_i386)/production/$(f)') '$(1)/i386-windows/' || exit ; \
$(WINEBUILD) --builtin '$(1)/i386-windows/d3d9.dll' || exit ; \
$(if $(filter x86_64,$(ARCH)),mkdir -p '$(1)/aarch64-windows' || exit ; \
	cp -c $(foreach f,d3d9.dll d3d9.pdb mtld3d.dll mtld3d.pdb,'$(2)/windows/target/arm64x/production/$(f)') '$(1)/aarch64-windows/' || exit ; \
	$(WINEBUILD) --builtin '$(1)/aarch64-windows/d3d9.dll' || exit ;) \
cp -c '$(2)/unix/target/$(UNIX_TARGET_arm64)/production/mtld3d.so' '$(1)/$(UNIX_WINEDIR_arm64)/' || exit ; \
$(call clone_tree,$(2)/unix/target/$(UNIX_TARGET_arm64)/production/mtld3d.so.dSYM,$(1)/$(UNIX_WINEDIR_arm64)/mtld3d.so.dSYM) || exit
endef
# Sets up the one tree both legs run in, this checkout's `.wine-isolated`,
# which the run takes down first (LEG_TREE_SETUP). The candidate's build is
# installed into the clone for the markers the prefix takes, and the prefix
# is booted and configured as every leg's is; then the layer is taken out of
# the clone's mtld3d tree again, and each leg's build is laid out in its
# layer directory.
BENCH_TREE_SETUP = $(call LEG_TREE_SETUP,$(ISOLATED_ROOT),$(call LEG_INSTALL,$(ISOLATED_ROOT)/sdk,$(CURDIR)/windows/target/$(PE_i386)/production,$(if $(filter x86_64,$(ARCH)),$(CURDIR)/windows/target/arm64x/production),$(CURDIR)/unix/target/$(UNIX_TARGET_arm64)/production)) ; $(call BENCH_TREE_STRIP,$(ISOLATED_ROOT)/sdk) ; $(call BENCH_LAYER_DIR,$(call bench_layers,base),$(BENCH_BASE_DIR)) ; $(call BENCH_LAYER_DIR,$(call bench_layers,cand),$(CURDIR))
# The runner's `bench-ab` command both runs of `make bench-ab` share, the
# first and its confirmation run, run from E2E_RUNNER_DIR; each adds its own
# `--out`, and the confirmation run `--confirm`, then `--` and the binary.
# The confirmation run reuses `--report`: the report there is then the first
# run's followed by what the confirmation run settled.
BENCH_AB_RUNNER = unset MTL_CAPTURE_ENABLED && WINEDEBUG= MTL_DEBUG_LAYER=0 MTL_HUD_ENABLED=0 \
	$(E2E_RUNNER) bench-ab --runs $(RUNS) --timeout $(BENCH_TIMEOUT) --wait-idle $(BENCH_WAIT_IDLE) \
	--base-wine '$(ISOLATED_ROOT)/sdk/bin/wine' --base-prefix '$(ISOLATED_ROOT)/prefix' \
	--base-dlls '$(call bench_layers,base)' --base-stamp '$(BENCH_BASE_STAMP)' \
	--cand-wine '$(ISOLATED_ROOT)/sdk/bin/wine' --cand-prefix '$(ISOLATED_ROOT)/prefix' \
	--cand-dlls '$(call bench_layers,cand)' --cand-stamp '$(BENCH_CAND_STAMP)' \
	--config '$(BENCH_CONF_AB)' $(BENCH_FILTERS) \
	$(BENCH_HOST_FLAGS) $(if $(BENCH_CORPUS),--corpus-dir '$(BENCH_AB_OUT)/corpus') \
	$(if $(ACCEPT),--accept '$(ACCEPT)') $(BENCH_SAME_IMAGE) --report '$(BENCH_AB_OUT)/report.txt'
# The file a first run leaves in its directory when it failed by regressed
# rows alone, naming the benchmarks a confirmation run has to run again
# (`CONFIRM_FILE` in `unix/e2e/src/bench/confirm.rs`).
BENCH_CONFIRM_FILE := confirm-benches.txt
# Stops the persistent wineserver of the run's prefix, whatever state the run
# left it in; a tree that has no server is left as it is.
define BENCH_STOP_SERVERS
stop_servers() { [ -x '$(ISOLATED_ROOT)/sdk/bin/wineserver' ] && \
	WINEPREFIX='$(ISOLATED_ROOT)/prefix' '$(ISOLATED_ROOT)/sdk/bin/wineserver' -k >/dev/null 2>&1 ; true ; }
endef
# `make bench-ab` and `make clock-measure-ab` take BASE, its worktree, both
# stamps and the run's directory from here; AB_GOAL names the one that runs.
ifneq ($(filter bench-ab clock-measure-ab,$(MAKECMDGOALS)),)
AB_GOAL := $(firstword $(filter bench-ab clock-measure-ab,$(MAKECMDGOALS)))
ifeq ($(strip $(BENCH_SET)),)
$(error BENCH_SET is wow, full or a list of test-name filters, not empty)
endif
BENCH_BASE_SHA := $(shell git rev-parse --verify --quiet '$(BASE)^{commit}')
ifeq ($(BENCH_BASE_SHA),)
$(error `make $(AB_GOAL)` needs BASE=<ref>, the commit to compare this checkout against$(if $(BASE),; $(BASE) names none))
endif
BENCH_BASE_SHORT := $(shell git rev-parse --short=12 $(BENCH_BASE_SHA))
# Whether the checkout differs from its commit. Untracked files do not count,
# the same as for the layer stamp: the build compiles what the tree tracks,
# and a file nothing tracks is not part of it.
BENCH_DIRTY := $(shell git status --porcelain --untracked-files=no)
BENCH_CAND_SHORT := $(shell git rev-parse --short=12 HEAD)$(if $(BENCH_DIRTY),-dirty)
# A true A/A run: BASE is this checkout's commit and nothing in the tree differs.
BENCH_SAME_IMAGE := $(if $(filter $(BENCH_BASE_SHA),$(shell git rev-parse HEAD)),$(if $(BENCH_DIRTY),,--allow-same-image))
BENCH_BASE_DIR := $(BENCH_CHECKOUT)/.codex/worktrees/bench-base-$(BENCH_BASE_SHORT)
# The tree a run of the earlier layout, a Wine tree per leg, left in the base
# worktree; each run takes it down.
BENCH_BASE_ISO := $(BENCH_BASE_DIR)/.wine-isolated
# The stamp `unix/shared/build.rs` compiles in: `git describe --tags --always
# --match 'v[0-9]*'` of the commit, never `--dirty`, so a candidate with
# uncommitted changes carries its commit's stamp.
BENCH_BASE_STAMP := $(shell git describe --tags --always --match 'v[0-9]*' $(BENCH_BASE_SHA))
BENCH_CAND_STAMP := $(shell git describe --tags --always --match 'v[0-9]*')
BENCH_AB_OUT := $(if $(filter clock-measure-ab,$(AB_GOAL)),$(CLOCK_ROOT),$(BENCH_AB_ROOT))/$(BENCH_BASE_SHORT)-vs-$(BENCH_CAND_SHORT)-$(shell date +%Y%m%d-%H%M%S)
# Whether BASE carries the host emitter benchmark, read from its Makefile in
# git, since its worktree may not exist yet.
BENCH_HOST_AB := $(shell git show $(BENCH_BASE_SHA):Makefile 2>/dev/null | grep -q '^bench-host-build:' && echo 1)
# Whether BASE reads WINE_SDK as its one Wine and refuses the older variables.
BENCH_BASE_ONE_WINE := $(shell git show $(BENCH_BASE_SHA):Makefile 2>/dev/null | grep -q '^OLD_WINE_VARIABLES :=' && echo 1)
# The x86_64 leg builds BASE's own `windows-arm64x`, which a BASE from before
# the leg existed does not have.
ifeq ($(ARCH),x86_64)
ifeq ($(shell git show $(BENCH_BASE_SHA):Makefile 2>/dev/null | grep -q '^windows-arm64x:' && echo 1),)
$(error ARCH=x86_64 make bench-ab: BASE $(BENCH_BASE_SHORT) has no windows-arm64x target, so it has no ARM64X build to compare against)
endif
endif
# Whether this run runs it: BASE carries it and BENCH_SET asks for it.
BENCH_HOST_RUN = $(and $(BENCH_HOST_AB),$(BENCH_HOST_WANTED))
BENCH_HOST_FLAGS = $(if $(BENCH_HOST_RUN),--base-host '$(call BENCH_HOST_EXE,$(BENCH_BASE_DIR))' \
	--cand-host '$(call BENCH_HOST_EXE,$(CURDIR))' $(foreach f,$(BENCH_CORPUS),--host-corpus '$(call bench_corpus_copy,$(BENCH_AB_OUT),$(f))'))
endif
bench-ab:
	git -C '$(BENCH_CHECKOUT)' check-ignore -q '$(BENCH_BASE_DIR)' || \
		{ echo "make bench-ab: $(BENCH_CHECKOUT)/.codex is not ignored; add .codex/ to .git/info/exclude" >&2; exit 2; }
	[ -d '$(BENCH_BASE_DIR)' ] || git worktree add --detach '$(BENCH_BASE_DIR)' $(BENCH_BASE_SHA)
	test "$$(git -C '$(BENCH_BASE_DIR)' rev-parse HEAD)" = $(BENCH_BASE_SHA) || \
		{ echo "make bench-ab: $(BENCH_BASE_DIR) is not at $(BENCH_BASE_SHA); make clean-bench-ab removes it" >&2; exit 2; }
	$(call clean_isolated_at,$(BENCH_BASE_ISO))
	$(call clean_isolated_at,$(ISOLATED_ROOT))
	mkdir -p '$(BENCH_AB_OUT)'
	$(if $(BENCH_HOST_WANTED),$(if $(BENCH_HOST_AB),,@echo "make bench-ab: BASE $(BENCH_BASE_SHORT) has no host emitter benchmark; neither leg runs it"))
	env $(foreach v,$(PE_CC_EXPORTS),-u $(v)) $(BENCH_SUBMAKE) -C '$(BENCH_BASE_DIR)' $(BENCH_BASE_MAKE) $(BENCH_LEG_BUILD) >'$(BENCH_AB_OUT)/build-base.log' 2>&1 & base=$$!; \
		$(BENCH_SUBMAKE) $(BENCH_LEG_MAKE) $(BENCH_LEG_BUILD); cand=$$?; \
		wait $$base; base=$$?; \
		$(call bench_leg_failed,$$base,base leg's build,build-base.log); \
		[ $$base -eq 0 ] && [ $$cand -eq 0 ] || exit 2; \
		echo "make bench-ab: base leg built; its output is in $(BENCH_AB_OUT)/build-base.log"
	( $(BENCH_TREE_SETUP) ) > '$(BENCH_AB_OUT)/configure.log' 2>&1 & tree=$$!; \
		( $(BENCH_SUITE_ASSIGN) && cd $(E2E_RUNNER_DIR) && $(E2E_RUNNER_BUILD) ); built=$$?; \
		wait $$tree; tree=$$?; \
		$(call bench_leg_failed,$$tree,Wine tree's setup,configure.log); \
		[ $$tree -eq 0 ] && [ $$built -eq 0 ] || { $(BENCH_STOP_SERVERS); stop_servers; exit 2; }
	$(if $(BENCH_CORPUS),$(call bench_stage_corpus,$(BENCH_AB_OUT)))
	$(BENCH_STOP_SERVERS); trap stop_servers EXIT; \
	$(BENCH_SUITE_ASSIGN); built=$$suite; \
	$(BENCH_SUITE_COPY) || exit 2; \
	( cd $(E2E_RUNNER_DIR) && $(BENCH_AB_RUNNER) --out '$(BENCH_AB_OUT)' -- $$suite ); status=$$?; \
	if [ $$status -eq 1 ] && [ -f '$(BENCH_AB_OUT)/$(BENCH_CONFIRM_FILE)' ]; then \
		echo "make bench-ab: a confirmation run in a Wine tree set up afresh decides which regressed rows count"; \
		stop_servers; \
		( $(BENCH_TREE_SETUP) ) > '$(BENCH_AB_OUT)/configure-confirm.log' 2>&1; tree=$$?; \
		$(call bench_leg_failed,$$tree,Wine tree's setup for the confirmation run,configure-confirm.log); \
		[ $$tree -eq 0 ] || exit 2; \
		suite=$$built; $(BENCH_SUITE_COPY) || exit 2; \
		( cd $(E2E_RUNNER_DIR) && $(BENCH_AB_RUNNER) --out '$(BENCH_AB_OUT)/confirm' \
			--confirm '$(BENCH_AB_OUT)' -- $$suite ); status=$$?; \
	fi; \
	exit $$status

bench-compare:
	test -n '$(AB_DIR)' || { echo "make bench-compare needs AB_DIR=<a directory make bench-ab wrote>" >&2; exit 2; }
	cd $(E2E_RUNNER_DIR) && $(E2E_RUNNER) bench-compare '$(abspath $(AB_DIR))' \
		$(if $(ACCEPT),--accept '$(ACCEPT)') --report '$(abspath $(AB_DIR))/report-compare-$(shell date +%Y%m%d-%H%M%S).txt'

# `make clock-measure` measures the opt-in present clock (`present.clock`) on
# screen: tick-to-screen latency, drops, empty refreshes and off-pattern
# intervals per case (docs/BUILDING.md, Present clock, says how to read them).
# CLOCK_CASES names the cases of the probe
# `windows/tests/examples/clock_measure.rs`, each run once per round in a
# Wine process of its own that takes the case by its exact name, and
# CLOCK_ROUNDS (default 1) is how many rounds run. The probe is an example of
# the test crate, so neither `make test` nor CI builds or runs it.
# `scripts/clock-measure.py` runs it under `caffeinate -d`, waits for an
# idle machine before each run, keeps the Wine window frontmost, fails a run
# that lost the window, crashed, loaded another build or holds more than one
# case's output, stops the batch at a crash, and reads the numbers from the
# layer's `mtld3d::unix::present` trace. The configuration is the benchmarks'
# (BENCH_CONF) without the Main Thread Checker, then BENCH_CONFIG as for
# `make bench`. Each run's files, and `report.md` with the table, go under
# LOG_DIR (default `.codex/evidence/clock-measure` in the main checkout). It
# installs a PROD=1 build into WINE_SDK the way `make test` installs one and
# ends the prefix's Wine session after each run, so it runs only with
# ISOLATED=1. Exit 1 when a run failed or was not measured.
#
# `make clock-measure-ab BASE=<ref>` runs the same cases against BASE and this
# checkout, both built PROD=1 without the perf summary, in the one Wine tree
# `make bench-ab` sets up (BENCH_TREE_SETUP) and in its base worktree. The
# leg that goes first alternates from case to case (ABBA). It sets up its own
# tree and refuses ISOLATED=1, and a BASE whose presenter traces no clock
# ticks. The two legs must load two `mtld3d.so` images, except in an A/A run
# (BENCH_SAME_IMAGE).
#
# The A/B loop, the stamp check and the idle wait repeat what the runner's
# `bench-ab` does (`unix/e2e/src/bench/ab.rs` and `bench/machine.rs`); that
# runner is built around test binaries, their metrics files and ratio
# verdicts, none of which a run of the probe has.
#
# `make clock-measure-report CLOCK_DIR=<dir>` prints the table of a run's
# directory again and rewrites its `report.md` and each run's `summary.txt`.
#
# CLOCK_MODESET=1 runs the cases of either target with real mode-sets: the
# driver adds the compatdb rule `exe=*;emulate_modeset=false` after the
# WINE_COMPATDB rules of every Wine process it starts, so a fullscreen case's
# rate switches the display, and each run starts a Wine session of its own,
# whose desktop builds the display's own mode list under the rule. It fails a
# run whose Wine output lacks compatdb's line for the rule, which a Wine
# before Mach9 v0.8.0 does not print, a run whose layer logged that the mode
# set was refused, and a run of a case that asks for a rate whose layer's last
# `display at <N> Hz` line names another, as it does after an emulated mode
# set. A display whose mode CoreGraphics stops reporting after a run fails it
# and stops the batch, as one left in another mode does. Its default cases
# are the fixed-rate ones (CLOCK_MODESET_CASES): fullscreen at 50, 59.94 and
# 60 Hz, each with a clock at the rate and about a thousandth below and above
# it. Without it every process keeps compatdb's built-in rule, which keeps
# mode-sets virtual, as `make test` does. Either way a run after which the
# main display is not back in the mode the batch started in fails and stops
# the batch.
#
# The screen, the display's rate and the window's focus are part of what
# they measure: nothing else may run meanwhile, and the display stays awake.
CLOCK_MODESET ?=
CLOCK_MODESET_CASES := full50_49_95hz full50_50hz full50_50_05hz full59_59_88hz full59_59_94hz full59_60hz \
	full60_59_94hz full60_60hz full60_60_06hz
CLOCK_CASES ?= $(if $(filter 1,$(CLOCK_MODESET)),$(CLOCK_MODESET_CASES),full_50hz full_59_94hz full_60hz full_119_98hz full_120hz full_144hz full_240hz long_120hz)
CLOCK_ROUNDS ?= 1
CLOCK_CONF := $(BENCH_CONF);debug.mainThreadChecker=false$(if $(BENCH_CONFIG),;$(BENCH_CONFIG))
# `mtld3d::d3d9::display=info` keeps the mode-set lines, among them the one
# that says the rate a case asked for is not listed, which fails a
# CLOCK_MODESET=1 run.
CLOCK_LOG_FILTER := warn,mtld3d::unix=info,mtld3d::unix::present=trace,mtld3d::d3d9::display=info
CLOCK_SCRIPT := python3 -I '$(CURDIR)/scripts/clock-measure.py'
# The variables each leg's build sub-make is given, as BENCH_LEG_MAKE.
CLOCK_LEG_MAKE = PROD=1 PERF=0 WINE_SDK='$(WINE_SDK)'
CLOCK_BASE_MAKE = $(CLOCK_LEG_MAKE)$(if $(BENCH_BASE_ONE_WINE),, $(BENCH_OLD_LAYOUT))
CLOCK_EXAMPLE_BUILD = cargo +$(RUST_STABLE) build -p mtld3d-tests --target $(PE_i386) --example clock_measure
# $(1) = a run's directory. Copies the probe into its `bin`, which holds
# nothing else, for the reason BENCH_SUITE_COPY gives.
clock_bin_copy = rm -rf '$(1)/bin' && mkdir -p '$(1)/bin' && \
	cp -c '$(CURDIR)/windows/target/$(PE_i386)/debug/examples/clock_measure.exe' '$(1)/bin/'
# $(1) = a run's directory. The driver's `run` command; each target adds its
# Wine, prefix and legs.
clock_run = $(CLOCK_SCRIPT) run --out '$(1)' --exe '$(1)/bin/clock_measure.exe' --cases '$(CLOCK_CASES)' \
	--rounds $(CLOCK_ROUNDS) --config '$(CLOCK_CONF)' --log-filter '$(CLOCK_LOG_FILTER)' \
	$(if $(filter 1,$(CLOCK_MODESET)),--modeset)
ifneq ($(filter clock-measure clock-measure-ab,$(MAKECMDGOALS)),)
ifneq ($(ARCH),i686)
$(error ARCH=$(ARCH): the present clock probe is the i686 program against the i686 build; run it without ARCH)
endif
ifneq ($(filter-out 1,$(CLOCK_MODESET)),)
$(error CLOCK_MODESET=$(CLOCK_MODESET): 1 runs the cases with real mode-sets, and empty with emulated ones)
endif
endif
# The driver ends each run's Wine session with `wineserver -k`, which in a
# shared prefix would also end the Wine processes a game or another
# checkout runs there.
ifneq ($(filter clock-measure,$(MAKECMDGOALS)),)
ifneq ($(ISOLATED),1)
$(error `make clock-measure` ends every Wine process of its prefix after each run; run it with ISOLATED=1)
endif
CLOCK_STAMP := $(shell git describe --tags --always --match 'v[0-9]*')
CLOCK_OUT := $(CLOCK_ROOT)/$(shell git rev-parse --short=12 HEAD)$(if $(shell git status --porcelain --untracked-files=no),-dirty)-$(shell date +%Y%m%d-%H%M%S)
endif
# A BASE whose presenter traces no clock ticks has nothing for the driver to read.
ifneq ($(filter clock-measure-ab,$(MAKECMDGOALS)),)
ifeq ($(shell git show $(BENCH_BASE_SHA):unix/unix/src/metal/presenter/clock.rs 2>/dev/null | grep -q 'tick_us=' && echo 1),)
$(error `make clock-measure-ab`: BASE $(BENCH_BASE_SHORT) traces no `clock: seq= tick_us=` lines, so it has no present clock to measure)
endif
endif
clock-measure: install-windows-i686 install-unix-arm64
	$(MAKE) configure-test-prefix
	cd windows && $(CLOCK_EXAMPLE_BUILD)
	mkdir -p '$(CLOCK_OUT)' && $(call clock_bin_copy,$(CLOCK_OUT))
	$(call clock_run,$(CLOCK_OUT)) --wine '$(WINE_LOADER)' --prefix '$(TEST_PREFIX)' --leg this '$(CLOCK_STAMP)'

clock-measure-ab:
	git -C '$(BENCH_CHECKOUT)' check-ignore -q '$(BENCH_BASE_DIR)' || \
		{ echo "make clock-measure-ab: $(BENCH_CHECKOUT)/.codex is not ignored; add .codex/ to .git/info/exclude" >&2; exit 2; }
	[ -d '$(BENCH_BASE_DIR)' ] || git worktree add --detach '$(BENCH_BASE_DIR)' $(BENCH_BASE_SHA)
	test "$$(git -C '$(BENCH_BASE_DIR)' rev-parse HEAD)" = $(BENCH_BASE_SHA) || \
		{ echo "make clock-measure-ab: $(BENCH_BASE_DIR) is not at $(BENCH_BASE_SHA); make clean-bench-ab removes it" >&2; exit 2; }
	$(call clean_isolated_at,$(BENCH_BASE_ISO))
	$(call clean_isolated_at,$(ISOLATED_ROOT))
	mkdir -p '$(BENCH_AB_OUT)'
	env $(foreach v,$(PE_CC_EXPORTS),-u $(v)) $(BENCH_SUBMAKE) -C '$(BENCH_BASE_DIR)' $(CLOCK_BASE_MAKE) windows-i686 unix-arm64 >'$(BENCH_AB_OUT)/build-base.log' 2>&1 & base=$$!; \
		$(BENCH_SUBMAKE) $(CLOCK_LEG_MAKE) windows-i686 unix-arm64; cand=$$?; \
		wait $$base; base=$$?; \
		$(call bench_leg_failed,$$base,base leg's build,build-base.log); \
		[ $$base -eq 0 ] && [ $$cand -eq 0 ] || exit 2; \
		echo "make clock-measure-ab: base leg built; its output is in $(BENCH_AB_OUT)/build-base.log"
	( $(BENCH_TREE_SETUP) ) > '$(BENCH_AB_OUT)/configure.log' 2>&1 & tree=$$!; \
		( cd windows && $(CLOCK_EXAMPLE_BUILD) ); built=$$?; \
		wait $$tree; tree=$$?; \
		$(call bench_leg_failed,$$tree,Wine tree's setup,configure.log); \
		[ $$tree -eq 0 ] && [ $$built -eq 0 ] || { $(BENCH_STOP_SERVERS); stop_servers; exit 2; }
	$(call clock_bin_copy,$(BENCH_AB_OUT))
	$(BENCH_STOP_SERVERS); trap stop_servers EXIT; \
		$(call clock_run,$(BENCH_AB_OUT)) --wine '$(ISOLATED_ROOT)/sdk/bin/wine' --prefix '$(ISOLATED_ROOT)/prefix' \
		--leg base '$(BENCH_BASE_STAMP)' '$(call bench_layers,base)' \
		--leg cand '$(BENCH_CAND_STAMP)' '$(call bench_layers,cand)' $(BENCH_SAME_IMAGE)

clock-measure-report:
	test -n '$(CLOCK_DIR)' || { echo "make clock-measure-report needs CLOCK_DIR=<a directory make clock-measure wrote>" >&2; exit 2; }
	$(CLOCK_SCRIPT) report '$(abspath $(CLOCK_DIR))'

# The driver's own tests, against a stand-in Wine and stand-in macOS tools:
# the ABBA order, the checks that fail a run, and the analyzer's numbers.
test-clock-measure:
	python3 -I scripts/test-clock-measure.py

# `make bench-shape GAME_LOG=<layer log> BENCH_METRICS=<bench-<name>.metrics>`
# calibrates a benchmark's scene against a game: it reads the last complete
# frame the game dumped with Ctrl+Shift+P into passes and prints them beside the
# benchmark's `shape` lines, flagging draw counts off by more than 10 %,
# fixed-function shares off by more than 10 points, textures per draw off by
# more than 1.0, and a different pass count. Where the `shape` lines carry a
# state mix, it also flags blend, alpha-test, depth-write-off, cull-none and
# colour-mask-0 shares off by more than 10 points, and shader, texture and
# state switch counts and distinct shader and texture counts off by more than
# 15 % of the game's count or 5, whichever is larger. Exit 1 when anything is
# flagged.
# It runs nothing under Wine and judges no build; it is run by hand.
bench-shape:
	test -n '$(GAME_LOG)' -a -n '$(BENCH_METRICS)' || \
		{ echo "make bench-shape needs GAME_LOG=<a layer log with a Ctrl+Shift+P dump> and BENCH_METRICS=<a bench-<name>.metrics>" >&2; exit 2; }
	cd $(E2E_RUNNER_DIR) && $(E2E_RUNNER) bench-shape --game-log '$(abspath $(GAME_LOG))' \
		--metrics '$(abspath $(BENCH_METRICS))'

# The base worktrees `make bench-ab` keeps, each with its isolated Wine session
# and clones, taken down the way `clean-isolated` takes down a checkout's own.
clean-bench-ab:
	for wt in '$(BENCH_CHECKOUT)'/.codex/worktrees/bench-base-*; do \
		[ -d "$$wt" ] || continue ; \
		echo "==> $$wt" ; \
		$(call clean_isolated_at,$$wt/.wine-isolated) ; \
		git worktree remove --force "$$wt" ; \
	done

# The host emitter benchmark (NOT part of `make test` either):
# `windows/core/examples/emit_corpus.rs` times DXSO parsing and MSL emission
# and totals the size of the MSL, which is what Metal's compile time and so a
# first-use stutter grows with. It measures MSL only, not AIR. It always runs a
# synthetic fixed-function corpus and a synthetic SM1-SM3 one; BENCH_CORPUS
# (above) adds each named `mtld3d_shaders.bin`, whose records hold what their
# shaders are emitted from, as a corpus of its own, staged under the `host`
# directory's `corpus`. Game caches stay out of the tree, so this is how their
# shaders get measured. Like `test-unit` it builds for this machine's own arch
# and needs no install and no Wine; like `bench` it builds with the production
# profile unless PROD=0 asks for `release`. The table goes to stdout, and each
# corpus writes `bench-host_emit_<corpus>.metrics` into the `host` directory
# under LOG_DIR (default `.codex/evidence/bench`), apart from the files `make
# bench` writes and deletes. `bench-host-build` builds the benchmark without
# running it, which is how `make bench-ab` gets each leg's own.
BENCH_HOST_DIR := $(BENCH_DIR)/host
# The benchmark `bench-host-build` builds in the checkout $(1).
BENCH_HOST_EXE = $(1)/windows/target/$(UNIX_NATIVE_TARGET)/$(PROFILE)/examples/emit_corpus
BENCH_HOST_BUILD = cd windows && cargo +$(RUST_STABLE) build --profile $(PROFILE) -p mtld3d-core \
	--features mtld3d-core/disk-cache --target $(UNIX_NATIVE_TARGET) --example emit_corpus
bench-host-build:
	$(BENCH_HOST_BUILD)

bench-host: bench-host-build
	mkdir -p '$(BENCH_HOST_DIR)' && rm -f '$(BENCH_HOST_DIR)'/bench-host_emit_*.metrics
	$(call bench_stage_corpus,$(BENCH_HOST_DIR))
	'$(call BENCH_HOST_EXE,$(CURDIR))' --metrics '$(abspath $(BENCH_HOST_DIR))' \
		$(foreach f,$(BENCH_CORPUS),'$(call bench_corpus_copy,$(BENCH_HOST_DIR),$(f))')

# The shader cache inventory (no benchmark, no Wine): `make cache-inventory
# CACHE='<path> <path>'` builds the host emitter as `bench-host-build` does,
# in the default profile, and runs it with `--inventory`, which times nothing
# and writes no file. Per cache it prints how many stored shader records emit
# the same MSL body (MSL only, not AIR) under different keys, how many pipeline recipes are left
# once recipes name their shaders by body, how many distinct pipeline keys
# they build, also under a few candidate recipe rules, and which
# specialization inputs differ between records of one program that share a
# body (`windows/core/examples/emit_corpus/inventory.rs` says what each row
# counts). Each CACHE entry is a `mtld3d_shaders.bin`, or a directory: its own
# `mtld3d_shaders.bin` or, without one, the one in each directory directly
# under it. CACHE is split at spaces: to read a cache whose path has a space,
# copy it into a directory whose path has none, one
# `<name>/mtld3d_shaders.bin` apiece, and name that directory. A cache whose
# header this build cannot read gets one line with the version it found. A
# passing run prints the report and nothing else.
ifneq ($(filter cache-inventory,$(MAKECMDGOALS)),)
ifeq ($(strip $(CACHE)),)
$(error cache-inventory: CACHE names no cache; run make cache-inventory CACHE='<cache or directory> ...')
endif
endif
cache-inventory:
	@$(BENCH_HOST_BUILD) --quiet
	@'$(call BENCH_HOST_EXE,$(CURDIR))' --inventory $(foreach f,$(CACHE),'$(abspath $(f))')

fmt:
	cd windows && cargo +$(RUST_NIGHTLY) fmt
	cd unix && cargo +$(RUST_NIGHTLY) fmt

fmt-check:
	cd windows && cargo +$(RUST_NIGHTLY) fmt --check
	cd unix && cargo +$(RUST_NIGHTLY) fmt --check

clippy: clippy-pe-i686 clippy-pe-arm64x clippy-host clippy-native-d3d

# Four independent clippy legs, split by the target they lint for, so CI runs
# each as a step that names the leg when it fails. No --all-targets on the
# whole-workspace PE runs: that would build every member's test targets for
# PE, including mtld3d-core's
# apple-only objc2 dev-deps (the Metal compile checks in `dxso/emit/tests.rs`),
# which hard `compile_error!` off Apple. Lib/bin only there; mtld3d-tests'
# integration tests aren't covered by those runs, so its own per-crate pass
# lints all its targets (it has no apple dev-deps).
clippy-pe-i686:
	$(WINE_SDK_REQUIRE)
	$(LLVM_MINGW_REQUIRE)
	cd windows && cargo +$(RUST_STABLE) clippy --target $(PE_i386) $(DENY_WARNINGS)
	cd windows && cargo +$(RUST_STABLE) clippy -p mtld3d-tests --target $(PE_i386) --all-targets $(DENY_WARNINGS)
	# `unix/shared` ships into both worlds but is a member of only the unix
	# workspace, so the windows legs build it as a plain path dependency with no
	# lint table: its `cfg(target_family = "windows")` arms (the PE image-ID
	# reader) would otherwise be linted by nothing. Lint it on the PE target that
	# reaches them.
	cd unix && cargo +$(RUST_STABLE) clippy -p mtld3d-shared --target $(PE_i386) $(DENY_WARNINGS)

# The two halves of the ARM64X build, linted for the `cfg` arms the x86 target
# never takes, in the windows workspace and in `unix/shared` (its ARM64EC
# clock), the way `clippy-pe-i686` reaches the latter, and the e2e tests as
# the two legs of the ARM64X build run them: the aarch64 binaries of the
# native ARM64 leg and the x86_64 ones of the x86_64 legs.
clippy-pe-arm64x:
	$(WINE_SDK_REQUIRE)
	$(call ARM64X_REQUIRE_TARGETS,$(PE_x64))
	$(LLVM_MINGW_REQUIRE)
	for target in $(PE_arm64) $(PE_arm64ec); do \
		( cd windows && cargo +$(RUST_STABLE) clippy --target $$target $(DENY_WARNINGS) ) || exit ; \
		( cd unix && cargo +$(RUST_STABLE) clippy -p mtld3d-shared --target $$target $(DENY_WARNINGS) ) || exit ; \
	done
	cd windows && cargo +$(RUST_STABLE) clippy -p mtld3d-tests --target $(PE_arm64) --all-targets $(DENY_WARNINGS)
	cd windows && cargo +$(RUST_STABLE) clippy -p mtld3d-tests --target $(PE_x64) --all-targets $(DENY_WARNINGS)

# Everything that lints for this machine's own arch: mtld3d-core's test targets
# (the only place `#[cfg(test)]` blocks in the windows workspace are linted),
# with its `disk-cache` feature on as the Unix dylib builds it, and the whole
# unix workspace. The PE legs above lint mtld3d-core with the feature off, the
# way the DLLs build it.
clippy-host:
	cd windows && cargo +$(RUST_STABLE) clippy -p mtld3d-core --features mtld3d-core/disk-cache --target $(UNIX_NATIVE_TARGET) --all-targets $(DENY_WARNINGS)
	cd unix && cargo +$(RUST_STABLE) clippy --all-targets $(DENY_WARNINGS)

# The legs above and `test-unit` build without `cfg(perf_tracking)`, so the code
# a PERF=1 build adds (the perf telemetry in mtld3d-core, mtld3d-d3d9,
# mtld3d-shared and mtld3d-unix) and the tests gated on it would otherwise be
# compiled by nothing until a benchmark builds them. These two run the same legs
# again with MTLD3D_PERF=1, which the build scripts of those four crates read:
# `clippy-perf` the host leg and the i686 PE one (mtld3d-d3d9's perf code
# is linted for the i686 PE target alone: the native-d3d legs unset
# MTLD3D_PERF, and none of it differs by arch),
# `test-unit-perf` the host unit tests. `make check` runs both.
#
# Each workspace builds them into its `target/perf` (a relative
# CARGO_TARGET_DIR resolves against the recipe's `cd`), not into the default
# target directory. A crate whose build script reads MTLD3D_PERF rebuilds, with
# everything that depends on it, whenever the value changes, and a target
# directory keeps one build of each crate, so sharing it would rebuild both
# workspaces twice on every `make check` and once more on the `make test` after
# it. `PERF=` on the nested make overrides a PERF given to this one and keeps the
# `==> PERF=1` line out of a passing gate.
clippy-perf:
	MTLD3D_PERF=1 CARGO_TARGET_DIR=target/perf $(MAKE) PERF= clippy-host clippy-pe-i686

test-unit-perf:
	MTLD3D_PERF=1 CARGO_TARGET_DIR=target/perf $(MAKE) PERF= test-unit

# The native build: `d3d9`, the `d3d8` frontend and the unix side linked into
# one `libd3d9.dylib` for a macOS host, without Wine. No other leg compiles what
# `clippy-native-d3d` lints and `doc-native-d3d` documents, and
# `test-e2e-native-d3d` runs the e2e suite's macOS binary against it. The legs
# get their own target dir for the reason `target/perf` does. Every leg unsets
# MTLD3D_PERF, so `make check PERF=1` and
# `make test PERF=1` build no perf code into that dir, which no leg would lint.
NATIVE_D3D_ENV := env -u MTLD3D_PERF MTLD3D_NATIVE_D3D=1 CARGO_TARGET_DIR=target/native
# Where cargo puts the static library. The build's output, stdout and stderr
# in one file, is kept beside it for the native libraries rustc names in a
# note, which cargo repeats when it replays the output of a build it did not
# need to redo; a file of rustc's own (`--print native-static-libs=<file>`)
# would not be rewritten then, and could be the list of another build. The
# note is read without colour, which the build is told on its command line,
# since a command line wins over `CARGO_TERM_COLOR` and `term.color`.
NATIVE_D3D_OUT = $(CURDIR)/windows/target/native/$(UNIX_NATIVE_TARGET)/$(PROFILE)
NATIVE_D3D_BUILD_OUTPUT = $(NATIVE_D3D_OUT)/native-d3d-build.txt
# The macOS the dylib is built for, read from the cargo configuration that
# gives it to rustc and handed to the compile and the link alike, so an
# exported MACOSX_DEPLOYMENT_TARGET, which cargo's `[env]` would leave as it
# is, changes neither.
NATIVE_D3D_MACOS = $(shell sed -n 's/^MACOSX_DEPLOYMENT_TARGET = "\(.*\)"$$/\1/p' '$(CURDIR)/windows/.cargo/config.toml')
# Relative for the production assert gate, whose loop splits a path with spaces.
NATIVE_D3D_DYLIB_REL = windows/target/native/$(UNIX_NATIVE_TARGET)/$(PROFILE)/libd3d9.dylib
NATIVE_D3D_DYLIB = $(CURDIR)/$(NATIVE_D3D_DYLIB_REL)
# The symbols `libd3d9.dylib` exports, and the only ones it may: the link
# exports these and NATIVE_EXPORT_GATE fails a dylib that exports another.
NATIVE_D3D_EXPORTS := _Direct3DCreate9 _Direct3DCreate9Ex _Direct3DCreate8 _mtld3d_set_lock_memory_source \
	_mtld3d_set_max_fps
# Writes the `.dSYM` of a staged or bundled dylib; a variable so the
# Makefile's own tests can stage a file that is no Mach-O image.
DSYMUTIL := dsymutil
# Reads a dylib's export trie for NATIVE_EXPORT_GATE; a variable for the same
# reason.
DYLD_INFO := dyld_info

# The check that the native `libd3d9.dylib` $(1) exports exactly
# NATIVE_D3D_EXPORTS. It reads the export trie, the table `dlsym` and the
# dynamic linker look a name up in (`dyld_info -exports`), rather than the
# symbol table `nm -gU` lists: `nmedit` can make a symbol local in the one
# and leave it exported in the other. It names every symbol the dylib exports
# beyond the list, and every one of the list it lacks.
define NATIVE_EXPORT_GATE
dylib='$(1)' ; \
table=$$($(DYLD_INFO) -exports "$$dylib") || { echo "native-export-gate: cannot read the exports of $$dylib" >&2; exit 1; } ; \
actual=$$(printf '%s\n' "$$table" | awk '$$1 ~ /^0x/ { print $$2 }') ; \
status=0 ; \
for sym in $$actual ; do \
	case ' $(NATIVE_D3D_EXPORTS) ' in *" $$sym "*) ;; \
	*) echo "native-export-gate: $$dylib exports $$sym, which is not one of $(NATIVE_D3D_EXPORTS)" >&2; status=1 ;; esac ; \
done ; \
for sym in $(NATIVE_D3D_EXPORTS) ; do \
	printf '%s\n' "$$actual" | grep -q -x -F "$$sym" || { echo "native-export-gate: $$dylib does not export $$sym" >&2; status=1; } ; \
done ; \
[ $$status = 0 ]
endef

clippy-native-d3d:
	cd windows && $(NATIVE_D3D_ENV) cargo +$(RUST_STABLE) clippy -p d3d9 -p d3d8 --target $(UNIX_NATIVE_TARGET) $(DENY_WARNINGS)
	cd unix && $(NATIVE_D3D_ENV) cargo +$(RUST_STABLE) clippy -p mtld3d-unix --all-targets $(DENY_WARNINGS)
	# The macOS arm of the end-to-end harness and the one test binary built
	# for macOS; the binaries of their own and the examples are Win32 programs.
	cd windows && $(NATIVE_D3D_ENV) cargo +$(RUST_STABLE) clippy -p mtld3d-tests --target $(UNIX_NATIVE_TARGET) --lib --test e2e $(DENY_WARNINGS)

# `d3d9` is built as a static library and linked here, as the PE DLLs are,
# because rustc's link of a cdylib exports every symbol a crate gave a name
# of its own (objc2's `define_class!` names four statics per class), and
# `ld` neither narrows rustc's exported-symbols list with a second one, which
# it adds, nor takes `-unexported_symbol` or `-no_exported_symbols` beside
# it. The link takes what rustc's link of a cdylib passes `cc` (`-dynamiclib
# -nodefaultlibs -Wl,-dead_strip`, the deployment target, and the native
# libraries rustc names for the static library, in its order, duplicates
# kept, so `ld`'s warning about them is off) with NATIVE_D3D_EXPORTS as the
# only exports; `-u` pulls each from the archive. It leaves out three things
# rustc does. Its `symbols.o`, which references every `#[used]` static, is
# not linked, so `ld` loads an archive member only for a symbol something
# needs, and a `#[used]` static in a member nothing else needs is dropped:
# `make audit` confines `#[used]` to the Win32 arm (docs/CONVENTIONS.md).
# `ZERO_AR_DATE` is not set, and `SDKROOT` is not asked of `xcrun`: rustc
# writes its archive members with a zero date, which the debug map's object
# entries then carry, and `cc` finds the SDK itself. So one archive links to
# one file, byte for byte, which is what lets the `release-native-d3d` job
# test the file it packed (`bundle-native-d3d`). The install name is
# `@rpath/libd3d9.dylib`, as `unix-arm64` gives the `.so` one, rather than
# the path of the file in the build directory. Every native dylib comes from
# here: the native leg's, the stage's and the bundle's. A build that passes
# prints nothing; one that fails shows cargo's whole output.
native-d3d:
	[ '$(words $(NATIVE_D3D_MACOS))' = 1 ] || { echo "native-d3d: windows/.cargo/config.toml must set MACOSX_DEPLOYMENT_TARGET = \"<version>\" on exactly one line; it gives '$(NATIVE_D3D_MACOS)'" >&2; exit 1; }
	mkdir -p '$(NATIVE_D3D_OUT)'
	cd windows && $(NATIVE_D3D_ENV) MACOSX_DEPLOYMENT_TARGET='$(NATIVE_D3D_MACOS)' cargo +$(RUST_STABLE) rustc --color never \
		--profile $(PROFILE) -p d3d9 --target $(UNIX_NATIVE_TARGET) --crate-type staticlib -- --print native-static-libs \
		> '$(NATIVE_D3D_BUILD_OUTPUT)' 2>&1 || { status=$$? ; cat '$(NATIVE_D3D_BUILD_OUTPUT)' >&2 ; exit $$status ; }
	libs=$$(sed -n 's/^note: native-static-libs: //p' '$(NATIVE_D3D_BUILD_OUTPUT)' | sort -u) ; \
	count=$$(printf '%s' "$$libs" | grep -c .) ; \
	[ "$$count" = 1 ] || { cat '$(NATIVE_D3D_BUILD_OUTPUT)' >&2 ; \
		echo "native-d3d: the build's output above holds $$count different 'note: native-static-libs:' lines; the link needs exactly one" >&2 ; exit 1 ; } ; \
	cc --target=$(UNIX_NATIVE_TARGET) -mmacosx-version-min=$(NATIVE_D3D_MACOS) -dynamiclib -nodefaultlibs -Wl,-dead_strip -Wl,-no_warn_duplicate_libraries \
		-Wl,-install_name,@rpath/libd3d9.dylib $(foreach sym,$(NATIVE_D3D_EXPORTS),-Wl,-exported_symbol,$(sym) -Wl,-u,$(sym)) \
		-o '$(NATIVE_D3D_DYLIB)' '$(NATIVE_D3D_OUT)/libd3d9.a' $$libs
	$(call NATIVE_EXPORT_GATE,$(NATIVE_D3D_DYLIB))

# The native build's two release archives, apart from `bundle` and mirroring
# its pair. `mtld3d-native-d3d.tar.xz` holds the production `libd3d9.dylib`,
# `NATIVE.md` as its `README.md`, `mtld3d.conf` and `LICENSE`;
# `mtld3d-native-d3d-debug.tar.xz` holds the dylib's `.dSYM` and a `BUILD`
# file naming the build, as `bundle`'s debug archive does. PROD=1 by default,
# with the checks `bundle` runs, the production assert gate and the
# build-identity stamp. `dsymutil` reads the file under its final name, as
# `unix-arm64` does, and writes the `.dSYM` into the debug archive's
# directory. `make test-e2e-native-d3d PROD=1` links the file again from the
# same static library, byte for byte the same (`native-d3d` says why), and
# runs the suite against it, which the `release-native-d3d` job does before
# it compares the two files and hands the archives to the draft.
NATIVE_D3D_BUNDLE_OUT   := $(CURDIR)/windows/target/mtld3d-native-d3d.tar.xz
NATIVE_D3D_BUNDLE_STAGE := $(CURDIR)/windows/target/bundle-native-d3d
NATIVE_D3D_DEBUG_OUT    := $(CURDIR)/windows/target/mtld3d-native-d3d-debug.tar.xz
NATIVE_D3D_DEBUG_STAGE  := $(CURDIR)/windows/target/bundle-native-d3d-debug

bundle-native-d3d: native-d3d
	$(call PRODUCTION_ASSERT_CHECK,$(NATIVE_D3D_DYLIB_REL))
	rm -rf '$(NATIVE_D3D_BUNDLE_STAGE)' '$(NATIVE_D3D_BUNDLE_OUT)' '$(NATIVE_D3D_DEBUG_STAGE)' '$(NATIVE_D3D_DEBUG_OUT)'
	mkdir -p '$(NATIVE_D3D_BUNDLE_STAGE)' '$(NATIVE_D3D_DEBUG_STAGE)'
	cp -c '$(NATIVE_D3D_DYLIB)' '$(NATIVE_D3D_BUNDLE_STAGE)/libd3d9.dylib'
	LC_ALL=C grep -a -q -F "$(BUILD_ID)" '$(NATIVE_D3D_BUNDLE_STAGE)/libd3d9.dylib' || { echo "bundle-native-d3d: libd3d9.dylib is not stamped $(BUILD_ID); it was built at another commit, rebuild it" >&2; exit 1; }
	cp -c '$(CURDIR)/NATIVE.md' '$(NATIVE_D3D_BUNDLE_STAGE)/README.md'
	cp -c '$(CURDIR)/mtld3d.conf' '$(CURDIR)/LICENSE' '$(NATIVE_D3D_BUNDLE_STAGE)/'
	tar -cJf '$(NATIVE_D3D_BUNDLE_OUT)' -C '$(NATIVE_D3D_BUNDLE_STAGE)' libd3d9.dylib README.md mtld3d.conf LICENSE
	$(DSYMUTIL) -o '$(NATIVE_D3D_DEBUG_STAGE)/libd3d9.dylib.dSYM' '$(NATIVE_D3D_BUNDLE_STAGE)/libd3d9.dylib'
	echo $(BUILD_ID) > '$(NATIVE_D3D_DEBUG_STAGE)/BUILD'
	tar -cJf '$(NATIVE_D3D_DEBUG_OUT)' -C '$(NATIVE_D3D_DEBUG_STAGE)' libd3d9.dylib.dSYM BUILD

# The conventions clippy can't express: doc-comment shape, the Clone/Copy derive
# inventory, and the handful of patterns that are banned or confined to a known
# set of files. See docs/CONVENTIONS.md § Mechanical audit.
audit:
	./scripts/audit.sh

test-isolation:
	python3 scripts/test-isolation.py

test-e2e-discovery:
	python3 scripts/test-e2e-discovery.py

# The NotProton plugin: the layout of its archive and its update script, on
# archives packed from stand-in binaries and a server on the loopback
# interface. NOTPROTON_ARCHIVE=<mtld3d-notproton.tar.xz> also checks that
# archive, as CI does with the one it releases.
test-notproton:
	$(if $(NOTPROTON_ARCHIVE),NOTPROTON_ARCHIVE='$(abspath $(NOTPROTON_ARCHIVE))') python3 -I scripts/test-notproton.py

# rustdoc's own lints, which no other target sees: broken and private intra-doc
# links, malformed HTML in doc comments. `audit` gates the *shape* of a doc block
# and clippy gates its prose; only rustdoc knows whether its links resolve.
# `build.warnings` covers rustdoc warnings too, so no RUSTDOCFLAGS needed.
# Every leg passes `--document-private-items`: without it rustdoc resolves only
# the links of items a crate's public API reaches, and most modules are private.
# Three legs: the windows workspace for a PE target, the unix workspace for the
# host, and the native build, whose `cfg` arms neither of the others takes.
doc: doc-windows doc-unix doc-native-d3d

# The windows workspace is documented for a PE target, not the host: the shim is
# a `cdylib` with raw-dylib imports that only builds for *-pc-windows-msvc, and
# d3d9 builds for the host only as the native build, under MTLD3D_NATIVE_D3D,
# so a host run would skip the one and fail on the other. i686 covers every
# member. The first run builds mtld3d-core as the DLLs do, without
# `disk-cache`; the second documents it again with the feature on, since the
# unix workspace's `--no-deps` run does not document the path dependency and
# nothing else would check the shader cache's links.
doc-windows:
	$(WINE_SDK_REQUIRE)
	$(LLVM_MINGW_REQUIRE)
	cd windows && cargo +$(RUST_STABLE) doc --no-deps --document-private-items --target $(PE_i386) $(DENY_WARNINGS)
	cd windows && cargo +$(RUST_STABLE) doc --no-deps --document-private-items -p mtld3d-core --features mtld3d-core/disk-cache --target $(PE_i386) $(DENY_WARNINGS)

doc-unix:
	cd unix && cargo +$(RUST_STABLE) doc --no-deps --document-private-items $(DENY_WARNINGS)

# The native build's crates as `clippy-native-d3d` lints them, under the same
# environment and target dir: `d3d9` for this machine's arch, and `mtld3d-unix`
# with `cfg(native_d3d)`, which selects its native host.
doc-native-d3d:
	cd windows && $(NATIVE_D3D_ENV) cargo +$(RUST_STABLE) doc --no-deps --document-private-items -p d3d9 -p d3d8 --target $(UNIX_NATIVE_TARGET) $(DENY_WARNINGS)
	cd unix && $(NATIVE_D3D_ENV) cargo +$(RUST_STABLE) doc --no-deps --document-private-items -p mtld3d-unix $(DENY_WARNINGS)
	cd windows && $(NATIVE_D3D_ENV) cargo +$(RUST_STABLE) doc --no-deps --document-private-items -p mtld3d-tests --target $(UNIX_NATIVE_TARGET) $(DENY_WARNINGS)

# One command to run before every commit: formatting, the full clippy sweep, the
# PERF=1 clippy legs and unit tests, the conventions audit, the Makefile
# regressions, and the doc build. fmt-check first (fast, fails early on drift);
# clippy reuses the targets above; audit and the Makefile regressions are fast;
# doc stays last. Each leg is also its own target, so CI runs each as a step of
# its own instead of this sequence: the `PERF=1` legs in the check-perf job and
# every other leg in the check job.
check:
	$(MAKE) fmt-check
	$(MAKE) clippy
	$(MAKE) clippy-perf
	$(MAKE) audit
	$(MAKE) test-isolation
	$(MAKE) test-e2e-discovery
	$(MAKE) test-clock-measure
	$(MAKE) test-notproton
	$(MAKE) test-unit-perf
	$(MAKE) doc

clean:
	cd windows && cargo +$(RUST_STABLE) clean
	cd unix && cargo +$(RUST_STABLE) clean

# Where a Mach9 tree from v0.8.0 on keeps its tools, below its root.
WINE_APP_BIN := wine.app/Contents/SharedSupport/wine/bin

# Take down what ISOLATED=1 left under the isolated root $(1): the Wine session
# of its private prefix first, then the clones. Three steps, because a session
# is more than its server. Signalling the server alone leaves the service
# processes the prefix keeps (services.exe, the two winedevice.exe, plugplay.exe,
# svchost.exe, rpcss.exe) running, reparented to launchd, with their cwd in a
# prefix that is about to be deleted and their images mapped out of an SDK clone
# that is about to go with it.
#
# So the session is ended through the root's own `wineserver -k`, which takes
# the clients down with the server. The prefix is named on the command line
# rather than inherited, since the caller's WINEPREFIX is its own checkout's and
# every root this is called for may be another's. `-k` waits for the server to
# exit without a bound, and it execs a binary out of the tree that is about to
# go, so it runs in the background and gets five seconds before the helper
# itself is killed: a wedged prefix holds this root and no other. With no server
# up it returns at once and boots none.
#
# The server is then signalled by pid, which is how a root whose SDK clone is
# already gone is still taken down, and how one that did not answer `-k` ends:
# SIGTERM, five seconds, SIGKILL. A server is recognised by its executable path
# (`ps -o comm=`, one field however many spaces it holds), never by splitting a
# command line into words. In a Mach9 tree from v0.8.0 on that path is either
# the clone's `bin/wineserver`, for a server started by that name, or the one
# inside its `wine.app` (WINE_APP_BIN), for one the loader started: the loader
# finds the server beside its own libraries, whose path it resolves.
#
# Whatever is left is matched by what it holds open. A service process carries
# the Windows path `C:\windows\system32\winedevice.exe` as its `comm`, so its
# name says nothing about which checkout it belongs to, but its cwd is in the
# prefix and its images are mapped out of the SDK clone, and lsof reports both
# by path even once the tree is removed. Only a cwd and a mapped image count, so
# something that merely has a file under the root open is not taken for a member
# of the session. Each match is SIGTERMed, given five seconds, then SIGKILLed,
# and it is asked again for the same paths immediately before either signal, so
# a pid reused in between is left alone.
#
# The clones therefore only go once nothing is running out of them, and the one
# thing executed out of a directory that is about to be deleted is the bounded
# `-k` above. A delete can still meet files written into the tree meanwhile
# (a helper process on its way out, or macOS writing a `.DS_Store`), so it is
# tried again every half second for five seconds; a root still there after
# that fails the call, naming the processes that hold files under it (an
# `lsof +D` walk, affordable only on that path) or saying that none does. One logical shell line, so a caller that found a root of its own
# can run it inside a loop; $(1) arrives unquoted and is quoted here.
define clean_isolated_at
iso_root="$(1)" ; \
holds_isolated() { \
	lsof -n -P -w -a -p "$$1" -d cwd,txt -F n 2>/dev/null \
	| awk -v root="$$iso_root/" 'substr($$0, 1, 1) == "n" && substr($$0, 2, length(root)) == root { held = 1 } END { exit !held }' ; \
} ; \
if [ -x "$$iso_root/sdk/bin/wineserver" ]; then \
	WINEPREFIX="$$iso_root/prefix" "$$iso_root/sdk/bin/wineserver" -k >/dev/null 2>&1 & \
	ender=$$! ; \
	for i in 1 2 3 4 5 6 7 8 9 10; do \
		kill -0 $$ender 2>/dev/null || break ; \
		sleep 0.5 ; \
	done ; \
	kill -9 $$ender 2>/dev/null || true ; \
	wait $$ender 2>/dev/null || true ; \
fi ; \
for pid in $$(pgrep -f '/\.wine-isolated/sdk/.*bin/wineserver'); do \
	comm=$$(ps -o comm= -p $$pid 2>/dev/null) ; \
	[ "$$comm" = "$$iso_root/sdk/bin/wineserver" ] || [ "$$comm" = "$$iso_root/sdk/$(WINE_APP_BIN)/wineserver" ] || continue ; \
	kill $$pid 2>/dev/null || true ; \
	for i in 1 2 3 4 5 6 7 8 9 10; do \
		kill -0 $$pid 2>/dev/null || break ; \
		sleep 0.5 ; \
	done ; \
	kill -9 $$pid 2>/dev/null || true ; \
done ; \
left=$$(lsof -n -P -w -d cwd,txt -F pn 2>/dev/null \
	| awk -v root="$$iso_root/" '/^p/ { pid = substr($$0, 2); held = 0; next } held { next } /^n/ { if (substr($$0, 2, length(root)) == root) { print pid; held = 1 } }') ; \
for pid in $$left; do \
	holds_isolated $$pid && kill $$pid 2>/dev/null || true ; \
done ; \
for i in 1 2 3 4 5 6 7 8 9 10; do \
	alive="" ; \
	for pid in $$left; do kill -0 $$pid 2>/dev/null && alive="$$alive $$pid" || true ; done ; \
	[ -n "$$alive" ] || break ; \
	sleep 0.5 ; \
done ; \
for pid in $$alive; do \
	holds_isolated $$pid && kill -9 $$pid 2>/dev/null || true ; \
done ; \
removed= ; \
for i in 1 2 3 4 5 6 7 8 9 10; do \
	rm -rf "$$iso_root" 2>/dev/null ; \
	[ -e "$$iso_root" ] || { removed=1 ; break ; } ; \
	sleep 0.5 ; \
done ; \
[ -n "$$removed" ] || { \
	holders=$$(lsof -n -P -w +D "$$iso_root" 2>/dev/null) ; \
	echo "cannot remove $$iso_root: files kept appearing under it for 5 s" >&2 ; \
	if [ -n "$$holders" ]; then echo "processes holding files under it:" >&2 ; echo "$$holders" >&2 ; \
	else echo "no process holds a file open under it; something writes into it between deletes (Finder's .DS_Store, Spotlight)" >&2 ; fi ; \
	rm -rf "$$iso_root" ; \
	false ; \
}
endef

# The clones and the server of this checkout. Named after the knob rather than
# folded into `clean`, which is about cargo output and must stay usable while an
# isolated test is running.
clean-isolated:
	$(call clean_isolated_at,$(ISOLATED_ROOT))

# The same for what a removed checkout left behind. Two things can survive it:
# the clones, when the checkout went but its directory did not (a `git worktree
# remove` that only got as far as the entry, a prune, a hand-deleted `.git`),
# and the server, when the directory went but the process did not (`git worktree
# remove` takes the directory, not the process). So the environments are
# enumerated three ways, none of which needs a server to be running and none of
# which needs the checkout to still be there:
#
#   - the clones by their place on disk, one and two levels under every
#     directory that holds a checkout of this repository (the main one's parent,
#     and the parent of each worktree git lists), which is where a worktree
#     lives (`../mtld3d-foo`, `../mtld3d-issues/issue-N`) and where its
#     neighbours are left behind;
#   - the clones a checkout recorded in `ISOLATED_REGISTRY` when it made them,
#     which is the only thing that reaches a checkout kept somewhere else, and
#     is read filtered by what is still on disk;
#   - the environments by what a process of one holds open, which is all that is
#     left to name a checkout whose directory went with the worktree. A server
#     maps its own executable out of the SDK clone and the service processes it
#     leaves behind have their cwd in the prefix, so this reaches a session the
#     server no longer holds together, which asking `ps` for a name cannot: a
#     service process answers with a Windows path that names no checkout.
#
# What is still a checkout is then dropped from all three: a directory that
# carries its own `.git` that git can still resolve is in use, and its
# environment is that checkout's own `clean-isolated` to take down, never this
# sweep's. What is left is shut down through its own SDK clone while the clones
# are still there, its clones removed, and its processes signalled by pid, never
# by a pattern that could reach a checkout in use. A process is recognised by a
# path it holds, never by its command line, so an editor whose command line
# merely carries one (or this recipe under a shell) is never taken for a member
# of a session, and a path with a space in it is still one field.
#
# The list of roots is fed to the loop on a descriptor of its own with the
# loop's own input closed, so that nothing a takedown runs can read the roots
# still to come. The record is rewritten at the end to what is still on disk,
# which is how a line for a checkout that is gone leaves it.
clean-isolated-orphans:
	{ { dirname "$$(git rev-parse --path-format=absolute --git-common-dir)" ; \
	    git worktree list --porcelain | sed -n 's|^worktree ||p' ; \
	  } | while IFS= read -r checkout; do dirname "$$checkout" ; done | sort -u \
	  | while IFS= read -r near; do \
		for tree in "$$near"/*/.wine-isolated "$$near"/*/*/.wine-isolated; do \
			[ -d "$$tree" ] && dirname "$$tree" ; \
		done ; \
	  done ; \
	  [ -f '$(ISOLATED_REGISTRY)' ] && while IFS= read -r recorded; do \
		[ -d "$$recorded/.wine-isolated" ] && printf '%s\n' "$$recorded" ; \
	  done < '$(ISOLATED_REGISTRY)' ; \
	  lsof -n -P -w -d cwd,txt -F n 2>/dev/null \
	  | sed -n 's|^n\(/.*\)/\.wine-isolated/.*|\1|p' ; \
	} | sort -u | while IFS= read -r root <&3; do \
		{ [ -e "$$root/.git" ] && git -C "$$root" rev-parse --git-dir >/dev/null 2>&1 ; } && continue ; \
		echo "==> orphan of $$root" ; \
		$(call clean_isolated_at,$$root/.wine-isolated) ; \
	done 3<&0 0</dev/null
	if [ -f '$(ISOLATED_REGISTRY)' ]; then \
		while IFS= read -r recorded; do \
			[ -d "$$recorded/.wine-isolated" ] && printf '%s\n' "$$recorded" ; \
		done < '$(ISOLATED_REGISTRY)' > '$(ISOLATED_REGISTRY).new' ; \
		mv '$(ISOLATED_REGISTRY).new' '$(ISOLATED_REGISTRY)' ; \
	fi

upgrade:
	cd windows && cargo +$(RUST_STABLE) update
	cd unix && cargo +$(RUST_STABLE) update

upgrade-incompat:
	cd windows && cargo +$(RUST_STABLE) upgrade --incompatible && cargo +$(RUST_STABLE) update
	cd unix && cargo +$(RUST_STABLE) upgrade --incompatible && cargo +$(RUST_STABLE) update

# One-time bootstrap for a development machine or a CI runner. Split into leaves
# for the same reason the test and lint targets are: a host-only leg needs no
# nextest binary, and a CI leg no cargo-edit, so each piece stands alone and
# this is the everything-at-once aggregate. Neither llvm-mingw nor LLD is
# installed here (`docs/BUILDING.md`).
setup: setup-rust setup-nextest setup-dev setup-wine

setup-rust:
	@echo "==> rustup: install $(RUST_STABLE) and $(RUST_NIGHTLY) with the cross-compile targets"
	# `--profile minimal` plus the one component each toolchain is here for:
	# clippy for the lint legs (rustdoc travels with rustc, so `doc` is covered),
	# llvm-tools for the PE linker and archiver below, rustfmt for the fmt legs.
	# Nightly is only ever used for rustfmt; every build, lint and test leg runs
	# on stable.
	rustup toolchain install $(RUST_STABLE) --profile minimal --component clippy --component llvm-tools
	rustup target add --toolchain $(RUST_STABLE) \
		$(PE_i386) $(PE_x64) $(PE_arm64) $(PE_arm64ec) $(UNIX_TARGET_arm64)
	rustup toolchain install $(RUST_NIGHTLY) --profile minimal --component rustfmt
	# The PE linker and archiver, out of the toolchain's own llvm-tools rather
	# than a Homebrew LLVM: both LLD and llvm-ar choose their behaviour from the
	# name they are invoked under, so `lld-link` gets LLD's COFF driver and
	# `llvm-lib` gets llvm-ar's lib.exe-compatible mode, which is the syntax
	# cc-rs uses for an MSVC target. windows/.cargo/config.toml names both
	# without a path, so they go in the cargo bin directory, which rustup-init
	# and the CI runner image put on PATH and which CI caches as one unit with
	# the toolchain. A rustup that keeps its proxies elsewhere may not have made
	# that directory, so it is made here.
	@bin=$$(rustc +$(RUST_STABLE) --print sysroot)/lib/rustlib/$(UNIX_NATIVE_TARGET)/bin ; \
	dest=$${CARGO_HOME:-$$HOME/.cargo}/bin ; \
	echo "==> tools: $$dest/{lld-link,llvm-lib} -> $$bin/{rust-lld,llvm-ar}" ; \
	mkdir -p $$dest && \
	ln -sf $$bin/rust-lld $$dest/lld-link && \
	ln -sf $$bin/llvm-ar $$dest/llvm-lib

# The arm64 Wine of the release WINE_RELEASE pins, into WINE_RELEASE_TREE
# (WINE_RELEASE_FETCH): the default WINE_SDK and the tests every conformance
# leg runs. Fetched whatever WINE_SDK names, since the tests come from it
# either way; with it in place this prints nothing.
setup-wine:
	$(WINE_RELEASE_FETCH)

# Tooling only a person uses: cargo-edit backs `upgrade` and `upgrade-incompat`,
# which no CI leg runs, so it stays out of `setup-rust` rather than being rebuilt
# from source on every cold cache for nothing.
setup-dev:
	@echo "==> cargo: install/upgrade cargo-edit"
	cargo +$(RUST_STABLE) install --locked cargo-edit

# Populate the cargo registry for both workspaces without building anything.
# CI's build job runs this before it saves the registry cache, so the jobs that
# restore that cache start from a warm cargo home instead of each downloading
# the same crates again.
fetch:
	@echo "==> cargo: fetch dependencies for both workspaces"
	cd windows && cargo +$(RUST_STABLE) fetch
	cd unix && cargo +$(RUST_STABLE) fetch

# The prebuilt nextest, a universal binary, into the cargo bin directory, which
# is on PATH wherever cargo is. Only the host-native unit tests use it.
setup-nextest:
	@echo "==> nextest: $(NEXTEST_VERSION) prebuilt into $${CARGO_HOME:-$$HOME/.cargo}/bin"
	mkdir -p $${CARGO_HOME:-$$HOME/.cargo}/bin
	curl -LsSf https://get.nexte.st/$(NEXTEST_VERSION)/mac | tar zxf - -C $${CARGO_HOME:-$$HOME/.cargo}/bin
	$${CARGO_HOME:-$$HOME/.cargo}/bin/cargo-nextest nextest --version
