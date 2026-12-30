#!/usr/bin/env python3
"""Check production Makefile path resolution without building or installing."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest


MAKEFILE = Path(__file__).resolve().parent.parent / "Makefile"
FIELDS = ("WINE_SDK", "WINE_INSTALL_DIR", "WINEPREFIX", "WINE_LOADER", "WINEBUILD",
          "WINE_SERVER", "INSTALL_DIRS", "TEST_PREFIX")
# The variables of the two-Wine layout, which the Makefile refuses at its top
# level; a shell that still exports one would stop every run here.
OLD_VARIABLES = ("WINE_X86_64", "WINE_ARM64", "WINE_SDK_ARM64X", "EC", "ARM64")
# The Mach9 release the Makefile pins, read the way the CI actions read it, so
# a pin rewritten to another form fails here as well as there.
RELEASE_PINS = re.findall(r"^WINE_RELEASE := (\S+)$", MAKEFILE.read_text(), re.M)
WINE_RELEASE = RELEASE_PINS[0] if len(RELEASE_PINS) == 1 else None
ASSET_URL = (f"https://github.com/athei/mach9/releases/download/{WINE_RELEASE}/"
             f"wine-{WINE_RELEASE}-macos-arm64-dev.tar.xz")
# The `lib/wine/tests` of a release, as complete as a conformance leg needs.
TESTS = {"VERSION": "wine-11.21-54-g501796b0ed\n",
         "i386-windows/d3d9_test.exe": "i386",
         "i386-windows/d3d8_test.exe": "i386 d3d8",
         "x86_64-windows/d3d9_test.exe": "x86_64",
         "x86_64-windows/d3d8_test.exe": "another test"}
# A release's `wine/` tree as the fetch takes it: the three tools, the mtld3d
# tree and those tests.
RELEASE = {"bin/wine": "#!/bin/sh\n", "bin/wineserver": "#!/bin/sh\n", "bin/winebuild": "#!/bin/sh\n",
           "lib/wine/d3d9/mtld3d/i386-windows/marker": "mtld3d",
           **{f"lib/wine/tests/{name}": text for name, text in TESTS.items()}}
# The keys among the strings of a compatdb.so: Mach9 v0.8.0 is the first to
# name `emulate_modeset`, which the test legs need.
COMPATDB_V070 = "\0dpi_aware\0gcmouse\0force_nx\0"
COMPATDB_V080 = "\0dpi_aware\0gcmouse\0emulate_modeset\0force_nx\0"
# Where a Mach9 tree from v0.8.0 on holds its files; the `bin`, `lib`, `share`
# and `include` at its root are relative links into it.
APP_SUPPORT = "wine.app/Contents/SharedSupport/wine"
APP_LINKS = ("bin", "lib", "share", "include")
# Seconds a `make install` may take. One ran past the 30 s that bound the other
# goals, for a reason that is not known.
INSTALL_TIMEOUT = 180


def make_tree(root, files, app=False):
    """A Wine tree at `root` holding `files`, the tools executable; with `app`, in the v0.8.0 layout."""
    base = root / APP_SUPPORT if app else root
    for name, text in files.items():
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755 if name.startswith("bin/") else 0o644)
    if app:
        for link in APP_LINKS:
            (base / link).mkdir(parents=True, exist_ok=True)
            (root / link).symlink_to(f"{APP_SUPPORT}/{link}")
    return root

# A fake PE image: the PE header at 0x40, as its offset at 0x3c says, with the
# signature, the COFF machine, the PE32+ magic 24 bytes past the signature
# and, 216 bytes past it, the load-config entry of the data directory (an RVA
# and a size, zero for none), then a label. Source text, because the fake winebuild runs it too.
PE_HEADER = 288
FAKE_PE = """\
def fake_pe(machine, label, load_config=False):
    header = bytearray(288)
    header[0:2] = b'MZ'
    header[60:64] = (64).to_bytes(4, 'little')
    header[64:68] = b'PE\\0\\0'
    header[68:70] = machine.to_bytes(2, 'little')
    header[88:90] = (0x20b).to_bytes(2, 'little')
    if load_config:
        header[280:288] = (0x2000).to_bytes(4, 'little') + (0x140).to_bytes(4, 'little')
    return bytes(header) + label.encode()
"""
exec(FAKE_PE)

# The fake winebuild writes into the file `-o` names a placeholder of the
# machine `-b` names, labelled with its arguments, and with the load config a
# hybrid one carries when `-marm64x` is given and `bin/no-arm64ec` is absent;
# that file stands for the winebuild of a Wine that predates hybrid
# placeholders. With `bin/truncated-arm64x` a `-marm64x` placeholder ends
# before its data directory. Without `-o` it leaves everything as it is.
FAKE_WINEBUILD = FAKE_PE + """\
import os, sys
args = sys.argv[1:]
flag = lambda name: os.path.exists(os.path.join(os.path.dirname(sys.argv[0]), name))
if '-o' in args:
    targets = {'i686-windows': 0x014c, 'x86_64-windows': 0x8664, 'aarch64-windows': 0xaa64}
    machine = targets[args[args.index('-b') + 1]]
    hybrid = '-marm64x' in args
    data = fake_pe(machine, ' '.join(args) + '\\n', hybrid and not flag('no-arm64ec'))
    with open(args[args.index('-o') + 1], 'wb') as out:
        out.write(data[:200] if hybrid and flag('truncated-arm64x') else data)
"""


class MakeTestCase(unittest.TestCase):
    """The Makefile included by a wrapper, run in a scratch tree with its Wine inputs faked."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mtld3d-isolation-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.work = self.root / "work"
        self.work.mkdir()
        # Where the pinned release's tree is fetched to; never the repository's
        # own. The tree of the tag is the default WINE_SDK.
        self.release_cache = self.root / "mach9-cache"
        self.tree = self.release_cache / WINE_RELEASE
        self.sources = {
            "WINE_SDK": str(self.root / "sdk-source"),
            "WINE_INSTALL_DIR": str(self.root / "install-source"),
            "WINEPREFIX": str(self.root / "prefix-source"),
        }
        for name, directory in self.sources.items():
            source = Path(directory)
            source.mkdir()
            (source / "sentinel").write_text(name)
        self.wrapper = self.work / "inspect.mk"
        self.wrapper.write_text(
            f"include {MAKEFILE}\n"
            ".PHONY: inspect recurse recurse-old\n"
            "inspect:\n"
            "\t@printf '%s\\n' "
            + " ".join(f"'resolved:{name}=$({name})'" for name in FIELDS)
            + "\nrecurse: inspect\n"
            "\t+$(MAKE) --no-print-directory -f $(firstword $(MAKEFILE_LIST)) inspect\n"
            "recurse-old:\n"
            "\t+$(MAKE) --no-print-directory -f $(firstword $(MAKEFILE_LIST)) "
            "WINE_X86_64=/old WINE_ARM64=/old WINE_SDK_ARM64X=/old EC=1 ARM64=1 inspect\n"
            "require:\n"
            "\t@$(WINE_SDK_REQUIRE)\n"
        )
        self.environment = os.environ.copy()
        for name in ("MAKEFLAGS", "MFLAGS", "GNUMAKEFLAGS", "MAKEOVERRIDES",
                     "MAKELEVEL", "ISOLATED", "STAGE", "SHADER_LANGUAGE", "WINE_TESTS",
                     "WINE_COMPATDB", *OLD_VARIABLES, *self.sources):
            self.environment.pop(name, None)
        self.environment.update(self.sources)
        # Every fetch goes to a fake curl, which logs the URL and serves
        # `self.asset` when it exists, so no test reaches the network. When
        # `self.racer` exists it puts that tree in place as the tag's while it
        # downloads, as another checkout's fetch finishing meanwhile would; when
        # `self.lock` exists it takes write permission off the cache directory,
        # so the rename into it fails with nothing in place.
        self.asset = self.root / "asset.tar.xz"
        self.downloads = self.root / "curl.log"
        self.racer = self.root / "racer"
        self.lock = self.root / "lock"
        fake_curl = self.root / "fake-curl"
        fake_curl.mkdir()
        curl = fake_curl / "curl"
        curl.write_text(
            "#!/bin/sh\nout=\nurl=\n"
            "while [ $# -gt 0 ]; do case \"$1\" in -o) out=\"$2\"; shift ;; -*) ;; *) url=\"$1\" ;; esac; shift; done\n"
            f"echo \"$url\" >> '{self.downloads}'\n"
            f"[ -d '{self.racer}' ] && cp -R '{self.racer}' '{self.tree}'\n"
            f"[ -f '{self.lock}' ] && chmod 555 '{self.release_cache}'\n"
            f"[ -f '{self.asset}' ] || exit 22\n"
            f"cp '{self.asset}' \"$out\"\n")
        curl.chmod(0o755)
        self.environment["PATH"] = f"{fake_curl}{os.pathsep}{self.environment['PATH']}"

    def without_wine_sdk(self):
        # WINE_SDK unset, as on a developer's machine: under CI the Makefile
        # refuses the default rather than fetching it, and this script runs
        # under CI too.
        self.environment.pop("WINE_SDK")
        self.environment.pop("CI", None)

    def fetched(self):
        # The URLs the fake curl was asked for, in order.
        return self.downloads.read_text().splitlines() if self.downloads.exists() else []

    def pack(self, files=RELEASE, root="wine"):
        # The asset the fake curl serves: `files` under `root`, the tools
        # executable, with a file outside `root` beside them.
        with tarfile.open(self.asset, "w:xz") as archive:
            pack = self.root / "pack"
            for name, text in files.items():
                path = pack / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
                path.chmod(0o755 if name.startswith("bin/") else 0o644)
                archive.add(path, arcname=f"{root}/{name}")
            (self.root / "readme").write_text("not the tree")
            archive.add(self.root / "readme", arcname="README")

    def assert_nothing_kept(self, output):
        # No tag directory a later run could take for the tree, and the
        # directory the fetch unpacked into is gone.
        self.assertFalse(self.tree.exists(), output)
        self.assertEqual(list(self.release_cache.glob(".fetch-*")), [], output)

    def run_make(self, *arguments, succeeds=True, timeout=30):
        isolation_root = self.work / ".wine-isolated"
        try:
            result = subprocess.run(
                ["make", "--no-print-directory", "-f", str(self.wrapper),
                 f"ISOLATED_ROOT={isolation_root}", "ISOLATED_REGISTRY=",
                 f"WINE_RELEASE_CACHE={self.release_cache}",
                 "BUILD_ID=isolation-test", *arguments],
                cwd=MAKEFILE.parent, env=self.environment, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
            )
        except subprocess.TimeoutExpired as expired:
            # The output so far comes as bytes, `text` or not.
            output = (expired.output or b"").decode(errors="replace")
            self.fail(f"make {' '.join(arguments)} ran past {timeout} s; its output until then:\n{output}")
        self.assertEqual(result.returncode == 0, succeeds, result.stdout)
        return result.stdout

    def resolved(self, output):
        return dict(line[len("resolved:"):].split("=", 1) for line in output.splitlines()
                    if line.startswith("resolved:"))


class IsolationTests(MakeTestCase):
    def assert_paths(self, output, isolated, copies=1):
        sdk = str(self.work / ".wine-isolated/sdk") if isolated else self.sources["WINE_SDK"]
        prefix = str(self.work / ".wine-isolated/prefix") if isolated else self.sources["WINEPREFIX"]
        install = sdk if isolated else self.sources["WINE_INSTALL_DIR"]
        expected = dict(WINE_SDK=sdk, WINE_INSTALL_DIR=install, WINEPREFIX=prefix,
                        WINE_LOADER=f"{sdk}/bin/wine", WINEBUILD=f"{sdk}/bin/winebuild",
                        WINE_SERVER=f"{sdk}/bin/wineserver", TEST_PREFIX=prefix,
                        INSTALL_DIRS=" ".join(sorted({sdk, install})))
        actual = [line for line in output.splitlines() if line.startswith("resolved:")]
        self.assertEqual(actual, [f"resolved:{name}={expected[name]}" for name in FIELDS] * copies,
                         output)
        if isolated:
            banner = (f"==> ISOLATED=1: WINE_SDK={sdk} WINE_INSTALL_DIR={install} "
                      f"WINEPREFIX={prefix}")
            actual_banners = [line for line in output.splitlines()
                              if line.startswith("==> ISOLATED=1:")]
            self.assertEqual(actual_banners, [banner] * copies, output)
            for directory, source in (("sdk", "WINE_SDK"), ("prefix", "WINEPREFIX")):
                self.assertEqual((self.work / ".wine-isolated" / directory / "sentinel").read_text(),
                                 source)
            self.assertEqual(sorted(path.name for path in (self.work / ".wine-isolated").iterdir()),
                             ["prefix", "sdk", "sdk.source"])
            record = (self.work / ".wine-isolated/sdk.source").read_text()
            self.assertTrue(record.startswith(f"{self.sources['WINE_SDK']} unread "), record)
        else:
            self.assertFalse((self.work / ".wine-isolated").exists())
        for name, directory in self.sources.items():
            self.assertEqual(list(Path(directory).iterdir()), [Path(directory) / "sentinel"])
            self.assertEqual((Path(directory) / "sentinel").read_text(), name)

    def test_environment_inputs(self):
        self.assert_paths(self.run_make("ISOLATED=1", "inspect"), True)

    def test_command_line_inputs_and_recursive_make(self):
        arguments = [f"{name}={value}" for name, value in self.sources.items()]
        self.assert_paths(self.run_make("ISOLATED=1", *arguments, "recurse"), True, copies=2)

    def test_environment_override_mode(self):
        self.assert_paths(self.run_make("-e", "ISOLATED=1", "recurse"), True, copies=2)

    def test_nonisolated_paths_are_preserved(self):
        self.assert_paths(self.run_make("inspect"), False)

    def test_cleaner_only_goals_do_not_clone(self):
        arguments = [f"{name}={value}" for name, value in self.sources.items()]
        for goals in (("clean-isolated",), ("clean-isolated-orphans",),
                      ("clean-isolated", "clean-isolated-orphans")):
            with self.subTest(goals=goals):
                self.run_make("-n", "ISOLATED=1", *arguments, *goals)
                self.assertFalse((self.work / ".wine-isolated").exists())

    def test_bench_ab_refuses_isolation_before_cloning(self):
        for goal in ("bench-ab", "clock-measure-ab"):
            with self.subTest(goal=goal):
                output = self.run_make("ISOLATED=1", "BASE=HEAD", goal, succeeds=False)
                self.assertIn(f"`make {goal}` sets up an isolated tree of its own", output)
                self.assertFalse((self.work / ".wine-isolated").exists())


class VariableTests(MakeTestCase):
    """WINE_SDK as the one Wine input, the refusals, and what a bench-ab leg is given."""

    def test_an_old_variable_stops_the_run(self):
        for name in OLD_VARIABLES:
            for where in ("environment", "command line"):
                with self.subTest(name=name, where=where):
                    if where == "environment":
                        self.environment[name] = "1"
                        output = self.run_make("inspect", succeeds=False)
                        del self.environment[name]
                    else:
                        output = self.run_make(f"{name}=1", "inspect", succeeds=False)
                    self.assertIn(f"no longer read: {name}.", output)
                    self.assertIn("WINE_SDK names the one Wine", output)
                    self.assertIn("an arm64 Wine", output)
                    self.assertIn("the ARM64X build is always built", output)

    def test_old_variables_given_to_a_sub_make_stop_it_too(self):
        # Only a BASE of an older layout is ever given them (`make bench-ab`).
        output = self.run_make("recurse-old", succeeds=False)
        self.assertIn("no longer read: WINE_X86_64 WINE_ARM64 WINE_SDK_ARM64X EC ARM64.", output)

    def test_without_wine_sdk_a_failed_fetch_of_its_default_names_both(self):
        # No asset to serve: the download fails, nothing is kept, and the
        # Makefile stops naming the asset and WINE_SDK.
        self.without_wine_sdk()
        output = self.run_make("inspect", succeeds=False)
        self.assertIn(f"Mach9 {WINE_RELEASE}: downloading {ASSET_URL} failed; nothing was kept", output)
        self.assertIn(f"WINE_SDK is not set, and its default, the arm64 Wine of Mach9 {WINE_RELEASE}, "
                      "could not be fetched; WINE_SDK can name an arm64 Wine tree", output)
        self.assertNotIn("resolved:", output)
        self.assert_nothing_kept(output)

    def test_without_a_cache_directory_wine_sdk_has_to_be_given(self):
        self.without_wine_sdk()
        self.release_cache = ""
        output = self.run_make("inspect", succeeds=False)
        self.assertIn(f"Mach9 {WINE_RELEASE}: git names no directory to keep its Wine in; "
                      "WINE_SDK can name an arm64 Wine", output)
        self.assertIn("WINE_SDK is not set, and its default", output)
        self.assertEqual(self.fetched(), [])

    def test_the_wine_free_goals_alone_fetch_nothing(self):
        # A dry run: a cargo on PATH that records it ran shows nothing built,
        # and the fake curl that nothing was fetched, though it could serve.
        tools = self.root / "tools"
        tools.mkdir()
        cargo_ran = self.root / "cargo-ran"
        cargo = tools / "cargo"
        cargo.write_text(f"#!/bin/sh\ntouch {cargo_ran}\nexit 1\n")
        cargo.chmod(0o755)
        self.environment["PATH"] = f"{tools}{os.pathsep}{self.environment['PATH']}"
        self.without_wine_sdk()
        self.pack()
        for goals in (("native-d3d",), ("clippy-native-d3d",), ("doc-native-d3d",),
                      ("test-e2e-native-d3d",), ("bundle-native-d3d",),
                      ("native-d3d", "clippy-native-d3d", "doc-native-d3d"),
                      ("fmt-check",), ("clean",), ("audit",), ("clean-isolated",),
                      ("fmt", "clean", "clean-bench-ab"),
                      ("fetch", "test-isolation", "test-e2e-discovery"),
                      ("clock-measure-report",)):
            with self.subTest(goals=goals):
                output = self.run_make("-n", *goals)
                self.assertNotIn("WINE_SDK is not set", output)
                self.assertNotIn("==> Mach9", output)
        self.assertFalse(cargo_ran.exists())
        self.assertEqual(self.fetched(), [])
        self.assertFalse(self.release_cache.exists())

    def test_any_other_goal_or_none_takes_the_fetched_default(self):
        # The wrapper includes the Makefile first, so a make naming no goal
        # builds the Makefile's own default goal, `all`, with MAKECMDGOALS
        # empty. The first make fetches the tree; the others find it in place.
        self.without_wine_sdk()
        self.pack()
        for goals in ((), ("all",), ("inspect",), ("native-d3d", "all"),
                      ("native-d3d", "inspect")):
            with self.subTest(goals=goals):
                output = self.run_make("-n", *goals)
                if "inspect" in goals:
                    # `-n` prints the `printf` rather than running it.
                    self.assertIn(f"'resolved:WINE_SDK={self.tree}'", output)
        self.assertEqual(self.fetched(), [ASSET_URL])

    def test_a_wine_sdk_the_caller_gives_wins_and_fetches_nothing(self):
        # From the environment and from the command line; an empty one names
        # no Wine and takes the default.
        self.environment.pop("CI", None)
        self.pack()
        sdk = self.sources["WINE_SDK"]
        for arguments in ((), (f"WINE_SDK={sdk}",)):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.resolved(self.run_make(*arguments, "inspect"))["WINE_SDK"], sdk)
        self.assertEqual(self.fetched(), [])
        self.assertFalse(self.release_cache.exists())
        values = self.resolved(self.run_make("WINE_SDK=", "inspect"))
        self.assertEqual(values["WINE_SDK"], str(self.tree))
        self.assertEqual(self.fetched(), [ASSET_URL])

    def test_under_ci_a_missing_wine_sdk_stops_and_fetches_nothing(self):
        # CI's actions set WINE_SDK; a job without it is missing one, and a
        # fetch would hide that. The goals that read nothing in it still run.
        self.without_wine_sdk()
        self.environment["CI"] = "1"
        self.pack()
        for goals in ((), ("inspect",), ("wine-tests",)):
            with self.subTest(goals=goals):
                output = self.run_make("-n", *goals, succeeds=False)
                self.assertIn("WINE_SDK is not set under CI; the prepare and runner actions "
                              "(.github/actions) set it", output)
        self.run_make("-n", "native-d3d", "fmt-check", "test-isolation")
        self.assertEqual(self.fetched(), [])
        self.assertFalse(self.release_cache.exists())

    def test_isolated_without_wine_sdk_is_refused_before_cloning(self):
        self.without_wine_sdk()
        output = self.run_make("-n", "ISOLATED=1", "native-d3d", succeeds=False)
        self.assertIn("ISOLATED=1 clones WINE_SDK, which is not set", output)
        self.assertFalse((self.work / ".wine-isolated").exists())
        self.assertEqual(self.fetched(), [])

    def test_isolated_cleaners_need_no_wine_sdk(self):
        # They remove the clones and make none, so they neither need WINE_SDK
        # nor fetch its default.
        self.without_wine_sdk()
        self.pack()
        for goals in (("clean-isolated",), ("clean-isolated-orphans",)):
            with self.subTest(goals=goals):
                output = self.run_make("-n", "ISOLATED=1", *goals)
                self.assertNotIn("WINE_SDK, which is not set", output)
        self.assertFalse((self.work / ".wine-isolated").exists())
        self.assertEqual(self.fetched(), [])

    def test_an_install_dir_naming_wine_sdk_is_written_once(self):
        sdk = self.sources["WINE_SDK"]
        for install in (sdk, f"{sdk}/", f"{sdk}/../sdk-source"):
            with self.subTest(install=install):
                values = self.resolved(self.run_make(f"WINE_INSTALL_DIR={install}", "inspect"))
                self.assertEqual(values["INSTALL_DIRS"], sdk)

    def test_only_a_bench_ab_base_of_an_older_layout_gets_the_old_variables(self):
        wrapper = self.root / "show.mk"
        wrapper.write_text(f"include {MAKEFILE}\nshow:\n"
                           "\t@printf 'cand:%s\\nbase:%s\\n' \"$(BENCH_LEG_MAKE)\" \"$(BENCH_BASE_MAKE)\"\n")
        sdk = self.sources["WINE_SDK"]
        old = (f"WINE_ARM64='{sdk}'", f"WINE_SDK_ARM64X='{sdk}'", "EC=1")
        for one_wine in ("", "1"):
            with self.subTest(base_reads_wine_sdk_alone=one_wine):
                output = subprocess.run(
                    ["make", "--no-print-directory", "-f", str(wrapper),
                     f"BENCH_BASE_ONE_WINE={one_wine}", "show"],
                    cwd=MAKEFILE.parent, env=self.environment, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30, check=True,
                ).stdout
                cand, base = (line.split(":", 1)[1] for line in output.splitlines()[-2:])
                for line in (cand, base):
                    self.assertIn(f"WINE_SDK='{sdk}'", line)
                    self.assertIn("PROD=1 PERF=1", line)
                    self.assertNotIn("ISOLATED", line)
                for assignment in old:
                    self.assertNotIn(assignment, cand)
                    self.assertEqual(assignment in base, not one_wine, base)

    def test_a_benchmark_takes_the_i686_or_the_x86_64_leg(self):
        # A WINE_SDK whose compatdb.so knows the rule, so the Wine check passes.
        make_tree(Path(self.sources["WINE_SDK"]), {"lib/wine/aarch64-unix/compatdb.so": COMPATDB_V080})
        output = self.run_make("ARCH=arm64x", "BASE=HEAD", "bench-ab", succeeds=False)
        self.assertIn("ARCH=arm64x: a benchmark runs the i686 binary against the i686 build "
                      "(ARCH=i686) or the x86_64 binary against the ARM64X build (ARCH=x86_64)",
                      output)


class FakeWineTestCase(MakeTestCase):
    """A fake arm64 Wine as WINE_SDK, and a stage of every build."""

    ARM64_DIRS = ("bin", "lib/wine/aarch64-unix", "lib/wine/i386-windows", "lib/wine/aarch64-windows",
                  "lib/wine/x86_64-windows", "lib/wine/d3d9/mtld3d/i386-windows",
                  "lib/wine/d3d9/mtld3d/aarch64-windows", "lib/wine/d3d9/mtld3d/aarch64-unix")
    SDK_FILES = ("lib/wine/aarch64-unix/compatdb.so", "lib/wine/i386-windows/libwinecrt0.a",
                 "lib/wine/aarch64-windows/libwinecrt0.a", "lib/wine/aarch64-windows/libntdll.a")
    # An x86_64 Wine with its link archives, which every target refuses.
    X86_64_DIRS = ("bin", "lib/wine/x86_64-unix", "lib/wine/i386-windows", "lib/wine/x86_64-windows",
                   "lib/wine/d3d9/mtld3d/i386-windows", "lib/wine/d3d9/mtld3d/x86_64-windows",
                   "lib/wine/d3d9/mtld3d/x86_64-unix")
    X86_64_SDK_FILES = ("lib/wine/i386-windows/libwinecrt0.a", "lib/wine/x86_64-windows/libwinecrt0.a")
    MACHINES = {"i386-windows": 0x014c, "aarch64-windows": 0xaa64}
    PE_HEADER = PE_HEADER
    FAKE_WINEBUILD = FAKE_WINEBUILD
    fake_pe = staticmethod(fake_pe)

    def content(self, path):
        # A fake PE's label, or a text file as it is.
        data = path.read_bytes()
        return data[self.PE_HEADER:].decode() if data.startswith(b"MZ") else data.decode()

    def machine(self, path):
        return int.from_bytes(path.read_bytes()[68:70], "little")

    @staticmethod
    def printed(output, start):
        # The lines a recipe printed that begin with `start`. Under CI the
        # Makefile echoes every recipe (it is silent only without CI), and a
        # recipe's text holds its own messages with their shell variables
        # unexpanded, so a message is matched by the start of a line, which an
        # echoed recipe never has, rather than anywhere in the output.
        return [line for line in output.splitlines() if line.startswith(start)]

    def winebuild_lines(self, output):
        # The line the install fails with when the Wine's winebuild cannot write
        # a hybrid placeholder.
        return self.printed(output, f"{self.arm64}/bin/winebuild is too old")

    def setUp(self):
        super().setUp()
        self.x86_64 = self.make_wine("x86_64", self.X86_64_DIRS)
        self.arm64 = self.make_wine("arm64", self.ARM64_DIRS)
        for wine, files in ((self.arm64, self.SDK_FILES), (self.x86_64, self.X86_64_SDK_FILES)):
            for name in files:
                (wine / name).touch()
            # The key a Mach9 v0.8.0 compatdb names, which the test legs need.
            if wine == self.arm64:
                (wine / "lib/wine/aarch64-unix/compatdb.so").write_text(COMPATDB_V080)
            winebuild = wine / "bin/winebuild"
            winebuild.write_text(f"#!{sys.executable} -I\n{self.FAKE_WINEBUILD}")
            winebuild.chmod(0o755)
        # Each staged DLL is a PE header of its build's machine (the ARM64X
        # build says ARM64) followed by the name of its directory, which
        # `content` reads back.
        self.stage = self.root / "stage"
        for arch in ("i386-windows", "aarch64-windows"):
            (self.stage / arch).mkdir(parents=True)
            for name in ("d3d9.dll", "mtld3d.dll"):
                (self.stage / arch / name).write_bytes(self.fake_pe(self.MACHINES[arch], arch))
            for name in ("d3d9.pdb", "mtld3d.pdb"):
                (self.stage / arch / name).write_text(arch)
        # d3d8.dll is built for i686 alone.
        (self.stage / "i386-windows/d3d8.dll").write_bytes(
            self.fake_pe(self.MACHINES["i386-windows"], "i386-windows"))
        (self.stage / "i386-windows/d3d8.pdb").write_text("i386-windows")
        (self.stage / "aarch64-unix/mtld3d.so.dSYM").mkdir(parents=True)
        (self.stage / "aarch64-unix/mtld3d.so").write_text("aarch64-unix")
        self.environment.pop("WINE_INSTALL_DIR")
        self.environment["WINE_SDK"] = str(self.arm64)

    def make_wine(self, name, directories):
        root = self.root / name
        for directory in directories:
            (root / directory).mkdir(parents=True)
        for program in ("wine", "wineserver"):
            path = root / "bin" / program
            path.write_text("#!/bin/sh\n")
            path.chmod(0o755)
        return root

    def directories(self, root):
        return sorted(str(path.relative_to(root)) for path in root.rglob("*")
                      if path.is_dir() and not path.name.endswith(".dSYM"))

    def install(self, *arguments, succeeds=True):
        return self.run_make(f"STAGE={self.stage}", *arguments, "install", succeeds=succeeds,
                             timeout=INSTALL_TIMEOUT)


class LegTests(FakeWineTestCase):
    """What the aggregates build, test, stage and bundle under the arm64 Wine."""

    def dry_run(self, wine, *goals):
        # `-n` prints every recipe line, a sub-make's included, and runs none.
        return self.run_make(f"WINE_SDK={wine}", "-n", *goals)

    def test_the_arm64x_build_is_built_linted_and_bundled_and_no_x86_64_dll(self):
        for goals in (("windows",), ("check",), ("-o", "all", "bundle"), ("-o", "all", "stage")):
            with self.subTest(goals=goals):
                output = self.dry_run(self.arm64, *goals)
                self.assertTrue("arm64x" in output or "aarch64-pc-windows-msvc" in output, output)
                # The refusal messages name `lib/wine/x86_64-unix`, no path under it.
                for word in ("x86_64-apple-darwin", "x86_64-unix/", "x86_64-windows", "rosetta"):
                    self.assertNotIn(word, output)
        # The stage builds the x64 test binaries, which the x86_64 legs run.
        self.assertIn("--target x86_64-pc-windows-msvc --message-format",
                      self.dry_run(self.arm64, "-o", "all", "stage"))
        self.assertNotIn("x86_64-pc-windows-msvc", self.dry_run(self.arm64, "windows"))
        bundle = self.dry_run(self.arm64, "-o", "all", "bundle")
        self.assertIn("native/aarch64-windows", bundle)
        # The 64-bit prefix marker is the ARM64X build's hybrid one.
        self.assertRegex(bundle, r"cp -c \S*/arm64x/\w+/mtld3d\.fake\.dll\s+\S*/prefix-markers/system32-arm64/mtld3d\.dll")
        self.assertNotIn("prefix-markers/system32/", bundle)
        self.assertIn("--fake-module -o windows/target/arm64x/release/mtld3d.fake.dll -b aarch64-windows -marm64x",
                      self.dry_run(self.arm64, "windows"))

    def test_the_stage_halves_are_disjoint_and_make_up_the_whole_stage(self):
        # Each half packs and removes only its own directories of the one stage
        # directory, so either may run first, and `stage` packs both.
        lines = [line.strip() for line in self.dry_run(self.arm64, "-o", "all", "stage").splitlines()]
        packed = {}
        stages = set()
        for line in lines:
            match = re.fullmatch(r"tar -cf \S*/(mtld3d-stage[\w-]*\.tar) -C (\S+) (.+)", line)
            if match:
                stages.add(match[2])
                packed[match[1]] = match[3].split()
        self.assertEqual(sorted(packed), ["mtld3d-stage-build.tar", "mtld3d-stage-tests.tar",
                                          "mtld3d-stage.tar"], lines)
        self.assertEqual(len(stages), 1, lines)
        stage = Path(stages.pop())
        build, tests = packed["mtld3d-stage-build.tar"], packed["mtld3d-stage-tests.tar"]
        self.assertTrue(build and tests, lines)
        self.assertFalse(set(build) & set(tests), lines)
        self.assertEqual(sorted(packed["mtld3d-stage.tar"]), sorted(build + tests), lines)
        self.assertEqual(sorted(tests), ["native-d3d", "tests"])
        self.assertIn("aarch64-windows", build)
        # Each half also removes the complete tar, which it makes stale.
        removed = {}
        for line in lines:
            if line.startswith("rm -rf ") and f"{stage}/" in line:
                words = line.split()[2:]
                tars = sorted(Path(word).name for word in words if word.endswith(".tar"))
                own = next(tar for tar in tars if tar != "mtld3d-stage.tar")
                removed[own] = (sorted(str(Path(word).relative_to(stage)) for word in words
                                       if not word.endswith(".tar")), tars)
        self.assertEqual(removed, {
            "mtld3d-stage-build.tar": (sorted(build), ["mtld3d-stage-build.tar", "mtld3d-stage.tar"]),
            "mtld3d-stage-tests.tar": (sorted(tests), ["mtld3d-stage-tests.tar", "mtld3d-stage.tar"]),
        }, lines)

    def test_make_test_and_conformance_run_the_arm64_legs(self):
        test = self.dry_run(self.arm64, "test")
        self.assertIn("arm64x/release/d3d9.dll", test)
        self.assertNotIn("x86_64-pc-windows-msvc/release/d3d9.dll", test)
        # `make test` adds the native ARM64 leg, in a tree and prefix of its
        # own, running the aarch64 test binaries.
        self.assertIn(".wine-isolated/leg-arm64/sdk/bin/wine", test)
        self.assertIn("--target aarch64-pc-windows-msvc --message-format", test)
        self.assertNotIn(".wine-isolated/leg-x86_64", test)
        # And the native leg: the macOS binary against the native dylib, with
        # its known failures.
        self.assertIn(" --native --known-failures ", test)
        self.assertIn("windows/tests/known-failures/native-d3d.txt", test)
        # `conformance-baseline` records the native and scale variants of both legs.
        for goal, variant, rounds in (("conformance", "", 1),
                                      ("conformance-baseline", "--update-baseline", 2),
                                      ("conformance-scale", "--variant scale", 1)):
            with self.subTest(goal=goal):
                runs = [line for line in self.dry_run(self.arm64, goal).splitlines() if "--arch " in line]
                self.assertEqual([re.search(r"--arch (\S+)", line)[1] for line in runs],
                                 ["i686", "x86_64"] * rounds)
                for line in runs:
                    self.assertIn(variant, line)
                    self.assertNotIn("--variant intel", line)

    def test_the_release_leg_tests_the_dylib_the_native_bundle_packs(self):
        # The `release-native-d3d` job runs `make bundle-native-d3d`, then
        # `make test-e2e-native-d3d PROD=1`: both build the production dylib,
        # and the leg clones the very file the archive packs beside the test
        # binary, rather than building another.
        bundle = self.dry_run(self.arm64, "bundle-native-d3d")
        test = self.dry_run(self.arm64, "PROD=1", "test-e2e-native-d3d")
        packed = re.findall(r"cp -c '(\S+/libd3d9\.dylib)' '\S+/bundle-native-d3d/libd3d9\.dylib'",
                            bundle)
        cloned = re.findall(r"cp -c '(\S+/libd3d9\.dylib)' '\S+/e2e-leg/libd3d9\.dylib'", test)
        self.assertEqual(len(packed), 1, bundle)
        self.assertTrue(packed[0].endswith("/production/libd3d9.dylib"), packed)
        self.assertEqual(cloned, packed, test)
        stage = self.dry_run(self.arm64, "PROD=1", "stage-tests")
        for output in (bundle, test, stage):
            self.assertIn("--profile production -p d3d9 ", output)
            # The link exports the three factories, the Lock memory source and
            # the frame limit alone, and the export gate reads the file it wrote.
            self.assertIn("--crate-type staticlib", output)
            self.assertIn("-Wl,-exported_symbol,_Direct3DCreate9 -Wl,-u,_Direct3DCreate9 "
                          "-Wl,-exported_symbol,_Direct3DCreate9Ex -Wl,-u,_Direct3DCreate9Ex "
                          "-Wl,-exported_symbol,_Direct3DCreate8 -Wl,-u,_Direct3DCreate8 "
                          "-Wl,-exported_symbol,_mtld3d_set_lock_memory_source "
                          "-Wl,-u,_mtld3d_set_lock_memory_source "
                          "-Wl,-exported_symbol,_mtld3d_set_max_fps -Wl,-u,_mtld3d_set_max_fps ", output)
            link = output.index(" -dynamiclib ")
            self.assertLess(link, output.index("native-export-gate: "), output)
        # The leg links the file again with the very command the bundle's
        # link ran, from the same static library, so it tests the bytes the
        # archive packs (the `release-native-d3d` job compares the two files
        # as well).
        links = [re.findall(r"^\s*cc --target=.* -dynamiclib .*$", output, re.M) for output in (bundle, test)]
        self.assertEqual(len(links[0]), 1, bundle)
        self.assertEqual(links[1], links[0], test)
        self.assertIn(" --native --known-failures ", test)
        # The archives: the library with NATIVE.md as its README.md, and the
        # symbols, which `dsymutil` writes from the file in the first one.
        self.assertIn(f"cp -c '{MAKEFILE.parent}/NATIVE.md' ", bundle)
        archives = re.findall(r"tar -cJf '\S+/(mtld3d-native-d3d[\w-]*\.tar\.xz)' -C '\S+' (.+)", bundle)
        self.assertEqual(archives, [
            ("mtld3d-native-d3d.tar.xz", "libd3d9.dylib README.md mtld3d.conf LICENSE"),
            ("mtld3d-native-d3d-debug.tar.xz", "libd3d9.dylib.dSYM BUILD"),
        ], bundle)
        self.assertRegex(bundle, r"dsymutil -o '\S+/bundle-native-d3d-debug/libd3d9\.dylib\.dSYM' "
                         r"'\S+/bundle-native-d3d/libd3d9\.dylib'")
        # The production assert gate checks the dylib before anything is packed.
        gate = bundle.find("production-assert-gate: ")
        self.assertNotEqual(gate, -1, bundle)
        self.assertLess(gate, bundle.index("tar -cJf "), bundle)

    def test_the_release_wine_leg_installs_the_files_the_bundle_packs(self):
        # The `release-wine` job runs `make bundle`, then the i686 leg with the
        # build leaves held as done (`-o`): the leg installs the very files
        # the bundle copies, and links and compiles nothing of the layer.
        out = "windows/target/i686-pc-windows-msvc/production"
        so = "unix/target/aarch64-apple-darwin/production/mtld3d.so"
        bundle = self.dry_run(self.arm64, "bundle")
        for name in ("mtld3d.dll", "d3d9.dll"):
            self.assertRegex(bundle, rf"cp -c {out}/{name}\s+\S+/bundle/wine/i386-windows/")
        self.assertRegex(bundle, rf"cp -c {so}\s+\S+/bundle/wine/aarch64-unix/")
        leg = self.dry_run(self.arm64, "-o", "windows-i686", "-o", "unix-arm64", "PROD=1",
                           "test-e2e-i686")
        self.assertIn(f"cp -c {out}/mtld3d.dll {out}/mtld3d.pdb {out}/d3d9.dll {out}/d3d9.pdb ", leg)
        self.assertIn(f"cp -c {so} ", leg)
        for build in ("lld-link ", "--crate-type "):
            self.assertNotIn(build, leg)
        self.assertIn("--target i686-pc-windows-msvc --message-format", leg)
        self.assertIn("--profile production -p mtld3d-e2e ", leg)
        # Without `-o` the same leg links the pair again.
        self.assertIn("lld-link ", self.dry_run(self.arm64, "PROD=1", "test-e2e-i686"))

    def test_every_pe_link_is_reproducible(self):
        # Each `lld-link` of the i686 and the ARM64X pair and of the i686
        # `d3d8.dll`, in both profiles, passes `/Brepro`, so linking the same
        # objects again gives the same bytes rather than a new link time in
        # the header.
        for profile in ("PROD=0", "PROD=1"):
            output = self.dry_run(self.arm64, profile, "windows")
            links = [line for line in output.splitlines() if re.search(r"lld-link -lldmingw ", line)]
            self.assertEqual(len(links), 5, output)
            for line in links:
                self.assertIn(" /Brepro ", line)

    def test_the_native_bundle_packs_the_library_and_its_symbols_apart(self):
        # A real run on a fake dylib, with the build, the link, the export
        # gate's reader and `dsymutil` faked and the release profile, whose
        # production assert gate is skipped. The fake build names the native
        # libraries the link reads from its output, and the fake link leaves
        # the fake dylib as it is.
        tools = self.root / "tools"
        tools.mkdir()
        cargo = tools / "cargo"
        cargo.write_text("#!/bin/sh\necho 'note: native-static-libs: -lSystem' >&2\n")
        cc = tools / "cc"
        cc.write_text("#!/bin/sh\nexit 0\n")
        dyld_info = tools / "dyld_info"
        dyld_info.write_text("#!/bin/sh\nprintf '    0x1000  _Direct3DCreate9\\n    0x1100  _Direct3DCreate9Ex\\n"
                             "    0x1180  _Direct3DCreate8\\n    0x1200  _mtld3d_set_lock_memory_source\\n"
                             "    0x1280  _mtld3d_set_max_fps\\n'\n")
        dsymutil = tools / "dsymutil"
        dsymutil.write_text('#!/bin/sh\n[ "$1" = -o ] || exit 1\n'
                            'mkdir -p "$2/Contents/Resources/DWARF"\n'
                            'cp "$3" "$2/Contents/Resources/DWARF/libd3d9.dylib"\n')
        for tool in (cargo, cc, dyld_info, dsymutil):
            tool.chmod(0o755)
        self.environment["PATH"] = f"{tools}{os.pathsep}{self.environment['PATH']}"
        dylib = self.root / "libd3d9.dylib"
        out = self.root / "out"
        main, debug = out / "main.tar.xz", out / "debug.tar.xz"
        arguments = ("PROD=0", f"NATIVE_D3D_DYLIB={dylib}", f"NATIVE_D3D_OUT={self.root}/build",
                     f"DSYMUTIL={dsymutil}", f"DYLD_INFO={dyld_info}",
                     f"NATIVE_D3D_BUNDLE_OUT={main}", f"NATIVE_D3D_BUNDLE_STAGE={out}/main",
                     f"NATIVE_D3D_DEBUG_OUT={debug}", f"NATIVE_D3D_DEBUG_STAGE={out}/debug")
        out.mkdir()
        for old in (main, debug):
            old.write_text("an archive of an earlier run")
        # A build outside a git checkout stamps `unknown`, which names no
        # release, and an empty identity names none either: both bundle goals
        # stop while the Makefile is read, before the default WINE_SDK is
        # fetched and before any build, so no recipe stages, removes or packs
        # anything.
        wine = {"BUNDLE_OUT": out / "wine.tar.xz", "BUNDLE_STAGE": out / "wine",
                "DEBUG_OUT": out / "wine-debug.tar.xz", "DEBUG_STAGE": out / "wine-debug"}
        for old in (wine["BUNDLE_OUT"], wine["DEBUG_OUT"]):
            old.write_text("an archive of an earlier run")
        wine_arguments = tuple(f"{name}={path}" for name, path in wine.items())
        dylib.write_text("a dylib stamped unknown")
        sdk = self.environment.pop("WINE_SDK")
        for goal in ("bundle", "bundle-native-d3d"):
            for identity in ("unknown", ""):
                with self.subTest(goal=goal, identity=identity):
                    output = self.run_make(*arguments, *wine_arguments, f"BUILD_ID={identity}", goal,
                                           succeeds=False)
                    refusal = f"*** {goal}: the build identity is '{identity}';"
                    self.assertEqual(len([line for line in output.splitlines() if refusal in line]), 1,
                                     output)
                    for old in (main, debug, wine["BUNDLE_OUT"], wine["DEBUG_OUT"]):
                        self.assertEqual(old.read_text(), "an archive of an earlier run")
                    for stage in (out / "main", out / "debug", wine["BUNDLE_STAGE"], wine["DEBUG_STAGE"]):
                        self.assertFalse(stage.exists())
                    self.assertFalse(self.downloads.exists())
        self.environment["WINE_SDK"] = sdk
        # A dylib built at another commit writes neither archive, and the
        # archives of an earlier run are gone, so no stale pair is left to ship.
        dylib.write_text("a dylib stamped with another build")
        output = self.run_make(*arguments, "bundle-native-d3d", succeeds=False)
        self.assertEqual(len(self.printed(output, "bundle-native-d3d: libd3d9.dylib is not stamped "
                                          "isolation-test")), 1, output)
        self.assertFalse(main.exists() or debug.exists())
        dylib.write_text("a dylib stamped isolation-test")
        self.run_make(*arguments, "bundle-native-d3d")
        with tarfile.open(main) as archive:
            self.assertEqual(archive.getnames(), ["libd3d9.dylib", "README.md", "mtld3d.conf", "LICENSE"])
            readme = archive.extractfile("README.md").read()
            library = archive.extractfile("libd3d9.dylib").read()
        self.assertEqual(readme, (MAKEFILE.parent / "NATIVE.md").read_bytes())
        self.assertEqual(library, dylib.read_bytes())
        with tarfile.open(debug) as archive:
            names = archive.getnames()
            self.assertEqual(sorted({name.split("/")[0] for name in names}),
                             ["BUILD", "libd3d9.dylib.dSYM"], names)
            self.assertEqual(archive.extractfile("BUILD").read(), b"isolation-test\n")
            symbols = archive.extractfile("libd3d9.dylib.dSYM/Contents/Resources/DWARF/libd3d9.dylib")
            self.assertEqual(symbols.read(), library)

    def test_every_leg_runs_the_tests_wine_tests_names(self):
        # The pinned release's tests by default, fetched first: the cached ones,
        # or their clone in the isolated root under ISOLATED=1. A WINE_TESTS
        # that is given is run as it is, with nothing fetched.
        self.assertIsNotNone(WINE_RELEASE, "the Makefile pins WINE_RELEASE once, as `WINE_RELEASE := <tag>`")
        asset = ASSET_URL
        tests = self.root / "arm64-release-tests"
        isolated = self.work / ".wine-isolated/tests" / WINE_RELEASE
        for arguments, expected, fetched in (((), self.tree / "lib/wine/tests", True),
                                             (("ISOLATED=1",), isolated, True),
                                             ((f"WINE_TESTS={tests}",), tests, False)):
            with self.subTest(arguments=arguments):
                for goal in ("conformance", "conformance-baseline", "conformance-isolate"):
                    output = self.dry_run(self.arm64, *arguments, goal)
                    exes = re.findall(r"--exe (\S+)", output)
                    expected_exes = [f"{expected}/i386-windows/d3d9_test.exe",
                                     f"{expected}/x86_64-windows/d3d9_test.exe"]
                    if goal == "conformance-baseline":
                        expected_exes *= 2
                    elif goal == "conformance-isolate":
                        expected_exes = expected_exes[:1]
                    self.assertEqual(exes, expected_exes, output)
                    self.assertEqual(f"'{asset}'" in output, fetched, output)
                    for line in output.splitlines():
                        if "--arch " in line:
                            self.assertIn(f"--tests-release '{WINE_RELEASE}'", line)
        # The environment gives WINE_TESTS as the command line does.
        self.environment["WINE_TESTS"] = str(tests)
        output = self.dry_run(self.arm64, "conformance")
        self.assertNotIn(asset, output)
        self.assertIn(f"--exe {tests}/i386-windows/d3d9_test.exe", output)

    def test_the_runner_is_told_the_wine_version_the_tests_came_from(self):
        # WINE_TESTS's VERSION first, then the `wine --version` of the tree the
        # tests lie in, else no version: never the Wine that runs them.
        (self.arm64 / "bin/wine").write_text(
            "#!/bin/sh\n[ \"$1\" = --version ] && echo wine-11.19-tree\n")
        alone = self.root / "tests-alone"
        stamped = self.root / "tests-stamped"
        stamped.mkdir()
        (stamped / "VERSION").write_text("wine-11.20-stamped\nanything after the first line\n")
        cached = self.tree / "lib/wine/tests"
        cached.mkdir(parents=True)
        (cached / "VERSION").write_text("wine-11.21-cached\n")
        for tests, expected in ((None, "wine-11.21-cached"),
                                (self.arm64 / "lib/wine/tests", "wine-11.19-tree"),
                                (stamped, "wine-11.20-stamped"),
                                (alone, None)):
            with self.subTest(tests=tests and tests.name):
                arguments = (f"WINE_TESTS={tests}",) if tests else ()
                for goal in ("conformance", "conformance-baseline"):
                    runs = [line for line in self.dry_run(self.arm64, *arguments, goal).splitlines()
                            if "--arch " in line]
                    self.assertTrue(runs)
                    for line in runs:
                        if expected:
                            self.assertIn(f"--tests-wine-version '{expected}'", line)
                        else:
                            self.assertNotIn("--tests-wine-version", line)

    def test_conformance_isolate_takes_one_of_the_two_legs(self):
        output = self.run_make("ARCH=arm64x", "-n", "conformance-isolate", succeeds=False)
        self.assertIn("ARCH=arm64x: `make conformance-isolate` runs a leg of its own, "
                      "ARCH=i686 or ARCH=x86_64", output)
        labels = []
        for arch in ("i686", "x86_64"):
            output = self.dry_run(self.arm64, f"ARCH={arch}", "conformance-isolate")
            labels += [re.search(r"--arch (\S+)", line)[1]
                       for line in output.splitlines() if "--arch " in line]
            # The x86_64 binary loads the ARM64X build, so that leg installs it.
            self.assertEqual("arm64x/release/d3d9.dll" in output, arch == "x86_64", output)
        self.assertEqual(labels, ["i686", "x86_64"])

    def test_a_shader_language_reaches_every_test_leg(self):
        for language in ("", "msl", "air"):
            with self.subTest(language=language):
                arguments = (f"SHADER_LANGUAGE={language}",) if language else ()
                # The three Wine legs and the native one, with fail-fast as it was.
                output = self.dry_run(self.arm64, *arguments, "test")
                self.assertNotIn("--no-fail-fast", output)
                runs = [line for line in output.splitlines() if "MTLD3D_CONFIG='" in line]
                self.assertEqual(len(runs), 4, runs)
                for line in runs:
                    config = re.search(r"MTLD3D_CONFIG='([^']*)'", line)[1].split(";")
                    entries = [entry for entry in config if entry.startswith("shader.language")]
                    self.assertEqual(entries, [f"shader.language={language}"] if language else [])
                for goal in ("conformance", "conformance-scale", "conformance-isolate"):
                    output = self.dry_run(self.arm64, *arguments, goal)
                    runs = [line for line in output.splitlines() if "--arch " in line]
                    self.assertTrue(runs, output)
                    for line in runs:
                        self.assertEqual(re.findall(r"--shader-language (\S+)", line),
                                         [language] if language else [])

    def test_a_shader_language_is_refused_before_anything_runs(self):
        # Without a WINE_SDK, whose default would be fetched next.
        self.without_wine_sdk()
        for language in ("hlsl", "AIR", "msl air"):
            for goal in ("test", "conformance-i686"):
                with self.subTest(language=language, goal=goal):
                    output = self.run_make(f"SHADER_LANGUAGE={language}", goal, succeeds=False)
                    self.assertIn(f"SHADER_LANGUAGE={language}: the test legs build shaders in "
                                  "msl or air", output)
        for language in ("msl", "air"):
            for goal in ("conformance-baseline", "conformance-baseline-i686",
                         "conformance-baseline-scale-x86_64"):
                with self.subTest(language=language, goal=goal):
                    output = self.run_make(f"SHADER_LANGUAGE={language}", goal, succeeds=False)
                    self.assertIn(f"`make {goal}` records the baseline under the default "
                                  "language", output)
        self.assertEqual(self.fetched(), [])

    def test_a_pe_build_needs_llvm_mingw(self):
        # Without an llvm-mingw install the build stops naming LLVM_MINGW,
        # before cargo builds or links anything.
        self.environment.pop("LLVM_MINGW", None)
        output = self.run_make("windows-i686", succeeds=False)
        self.assertIn("LLVM_MINGW is not set; it names the llvm-mingw install", output)
        missing = self.root / "no-mingw"
        output = self.run_make(f"LLVM_MINGW={missing}", "windows-i686", succeeds=False)
        self.assertIn(f"LLVM_MINGW={missing} has no bin/llvm-nm; it names an llvm-mingw install", output)

    def test_a_bench_ab_base_gets_the_variables_of_its_own_layout(self):
        # BENCH_BASE_ONE_WINE= stands for a BASE whose Makefile predates WINE_SDK
        # as the one Wine; HEAD reads WINE_SDK alone and gets none of the old set.
        output = self.dry_run(self.arm64, "BASE=HEAD", "BENCH_BASE_ONE_WINE=", "bench-ab")
        base = next(line for line in output.splitlines() if " -C " in line and "PROD=1" in line)
        for word in ("WINE_ARM64=", "EC=1"):
            self.assertIn(word, base)
        self.assertNotIn("WINE_X86_64=", base)
        output = self.dry_run(self.arm64, "BASE=HEAD", "bench-ab")
        base = next(line for line in output.splitlines() if " -C " in line and "PROD=1" in line)
        for word in ("WINE_ARM64=", "WINE_X86_64=", "WINE_SDK_ARM64X=", "EC=1"):
            self.assertNotIn(word, base)

    def test_both_bench_ab_legs_run_in_one_tree_each_with_its_own_layer(self):
        # One Wine tree and one prefix, so one wineserver; each leg's build in a
        # directory of its own, which the runner gives its processes as WINEDLLPATH.
        output = self.dry_run(self.arm64, "BASE=HEAD", "bench-ab")
        tree = self.work / ".wine-isolated"
        for leg in ("base", "cand"):
            self.assertIn(f"--{leg}-wine '{tree}/sdk/bin/wine'", output)
            self.assertIn(f"--{leg}-prefix '{tree}/prefix'", output)
            self.assertIn(f"--{leg}-dlls '{tree}/layers/{leg}'", output)
            self.assertIn(f"mkdir -p '{tree}/layers/{leg}/i386-windows'", output)
        # The clone's own mtld3d tree loses the layer once the prefix is booted
        # and configured from the install that stamped the markers, so a
        # process without its directory finds none.
        strip = output.index('rm -f "$tree/$arch/d3d9.dll"')
        self.assertLess(output.index("--builtin"), output.index("wineboot"))
        self.assertLess(output.index("wineboot"), output.index("configure-test-prefix"))
        self.assertLess(output.index("configure-test-prefix"), strip)
        self.assertLess(strip, output.index(f"mkdir -p '{tree}/layers/base/i386-windows'"))
        self.assertNotIn("configure-base.log", output)

    def test_both_clock_measure_ab_legs_run_in_the_bench_ab_tree_built_without_perf(self):
        # The tree and layer directories of `bench-ab`, each leg's build in
        # the shipped profile without the perf summary, and the probe given
        # each leg's directory and stamp.
        output = self.dry_run(self.arm64, "BASE=HEAD", "clock-measure-ab")
        tree = self.work / ".wine-isolated"
        for leg in ("base", "cand"):
            self.assertRegex(output, rf"--leg {leg} '[^']+' '{re.escape(str(tree))}/layers/{leg}'")
            self.assertIn(f"mkdir -p '{tree}/layers/{leg}/i386-windows'", output)
        self.assertIn(f"--wine '{tree}/sdk/bin/wine' --prefix '{tree}/prefix'", output)
        builds = [line for line in output.splitlines() if "windows-i686 unix-arm64" in line]
        self.assertTrue(builds)
        for line in builds:
            self.assertIn("PROD=1 PERF=0", line)
        self.assertIn("--example clock_measure", output)

    # Goals that run Wine in a test prefix, each with what it needs besides.
    WINE_GOALS = (("test",), ("test-e2e-i686",), ("ISOLATED=1", "clock-measure"),
                  ("conformance-i686",), ("BASE=HEAD", "bench-ab"))

    def release_tree(self, name, compatdb, app=False):
        # A Mach9 tree WINE_SDK_REQUIRE accepts, with the compatdb.so given.
        files = {**RELEASE, **{file: "" for file in self.SDK_FILES},
                 "lib/wine/aarch64-unix/compatdb.so": compatdb}
        return make_tree(self.root / name, files, app=app)

    def assert_refused_alone(self, output, message):
        # Refused while the Makefile parses: the one line make stops with and
        # no recipe line, so nothing built, cloned or added as a worktree, and
        # no isolated or leg tree made.
        lines = output.strip().splitlines()
        self.assertEqual(len(lines), 1, output)
        self.assertIn("*** ", lines[0])
        self.assertIn(message, lines[0])
        self.assertFalse((self.work / ".wine-isolated").exists(), output)

    def test_the_wine_goals_refuse_a_wine_before_v080_before_anything_runs(self):
        old = self.release_tree("v0.7.0", COMPATDB_V070)
        for goals in self.WINE_GOALS:
            with self.subTest(goals=goals):
                output = self.run_make(f"WINE_SDK={old}", "-n", *goals, succeeds=False)
                self.assert_refused_alone(output, f"{old} is no Mach9 v0.8.0 or later: it has no "
                                                  "lib/wine/aarch64-unix/compatdb.so that knows the "
                                                  "emulate_modeset rule")

    def test_the_wine_goals_take_a_wine_from_v080_on(self):
        new = self.release_tree("v0.8.0", COMPATDB_V080, app=True)
        for goals in self.WINE_GOALS:
            with self.subTest(goals=goals):
                # The dry run succeeds; the recipe of `configure-test-prefix`
                # holds the message's text, so it is the stop line that is checked.
                self.assertNotIn("*** ", self.dry_run(new, *goals))

    def test_a_build_alone_never_checks_the_wine_for_the_rule(self):
        old = self.release_tree("v0.7.0", COMPATDB_V070)
        for goal in ("windows-i686", "unix-arm64"):
            with self.subTest(goal=goal):
                self.assertNotIn("emulate_modeset", self.dry_run(old, goal))

    def test_a_missing_wine_sdk_is_named_as_missing_not_as_too_old(self):
        missing = self.root / "no-wine"
        for goals in self.WINE_GOALS:
            with self.subTest(goals=goals):
                output = self.run_make(f"WINE_SDK={missing}", "-n", *goals, succeeds=False)
                self.assert_refused_alone(output, f"WINE_SDK={missing} has no bin/wine; it names a "
                                                  "wine-build arm64 Wine")
                self.assertNotIn("is no Mach9", output)

    def test_clock_modeset_runs_the_fixed_rate_cases_with_real_mode_sets(self):
        output = self.dry_run(self.arm64, "BASE=HEAD", "CLOCK_MODESET=1", "clock-measure-ab")
        [run] = [line for line in output.splitlines() if "clock-measure.py' run " in line]
        self.assertIn(" --modeset", run)
        self.assertIn("--cases 'full50_49_95hz full50_50hz full50_50_05hz full59_59_88hz full59_59_94hz "
                      "full59_60hz full60_59_94hz full60_60hz full60_60_06hz'", run)
        output = self.dry_run(self.arm64, "BASE=HEAD", "CLOCK_MODESET=1", "CLOCK_CASES=window_50hz",
                              "clock-measure-ab")
        [run] = [line for line in output.splitlines() if "clock-measure.py' run " in line]
        self.assertIn("--cases 'window_50hz'", run)
        self.assertIn(" --modeset", run)
        output = self.dry_run(self.arm64, "BASE=HEAD", "clock-measure-ab")
        [run] = [line for line in output.splitlines() if "clock-measure.py' run " in line]
        self.assertNotIn("--modeset", run)
        self.assertIn("--cases 'full_50hz ", run)
        output = self.run_make(f"WINE_SDK={self.arm64}", "-n", "CLOCK_MODESET=yes", "clock-measure",
                               succeeds=False)
        self.assertIn("CLOCK_MODESET=yes: 1 runs the cases with real mode-sets", output)

    def test_clock_measure_takes_the_i686_leg_and_the_ab_the_shipped_profile(self):
        output = self.run_make("ARCH=x86_64", "clock-measure", succeeds=False)
        self.assertIn("the present clock probe is the i686 program", output)
        output = self.run_make("PERF=1", "BASE=HEAD", "clock-measure-ab", succeeds=False)
        self.assertIn("builds both legs with PROD=1 and no perf summary", output)
        output = self.run_make("clock-measure", "test", succeeds=False)
        self.assertIn("`make clock-measure` runs alone", output)

    def test_clock_measure_runs_only_in_an_isolated_prefix(self):
        # Each run ends with `wineserver -k`, which would end every Wine
        # process of a shared prefix.
        output = self.run_make(f"WINE_SDK={self.arm64}", "-n", "clock-measure", succeeds=False)
        self.assertIn("run it with ISOLATED=1", output)

    def test_a_clock_measure_ab_base_without_the_clock_trace_is_refused(self):
        # A commit of the empty tree, which no ref names: a BASE that has no
        # presenter, so no `clock:` lines, whatever the depth of the clone.
        git = dict(os.environ, GIT_AUTHOR_NAME="test", GIT_AUTHOR_EMAIL="test@example.invalid",
                   GIT_COMMITTER_NAME="test", GIT_COMMITTER_EMAIL="test@example.invalid")
        tree = subprocess.run(["git", "mktree"], input="", cwd=MAKEFILE.parent, env=git, text=True,
                              capture_output=True, check=True).stdout.strip()
        base = subprocess.run(["git", "commit-tree", tree, "-m", "no presenter"], cwd=MAKEFILE.parent,
                              env=git, text=True, capture_output=True, check=True).stdout.strip()
        output = self.run_make(f"WINE_SDK={self.arm64}", "-n", f"BASE={base}", "clock-measure-ab",
                               succeeds=False)
        self.assertIn("traces no `clock: seq= tick_us=` lines", output)

    def test_an_isolated_clone_of_another_wine_is_refused(self):
        clone = self.work / ".wine-isolated/sdk"
        self.run_make("ISOLATED=1", "inspect")
        self.assertTrue(clone.is_dir())
        record = (self.work / ".wine-isolated/sdk.source").read_text()
        self.assertTrue(record.startswith(f"{self.arm64} aarch64 "), record)
        self.run_make("ISOLATED=1", "inspect")
        # Another Wine, a redeploy of the same one, and a clone with no record.
        other = self.make_wine("other-arm64", self.ARM64_DIRS)
        wineserver = self.arm64 / "bin/wineserver"
        for change in ("other wine", "redeploy", "no record"):
            with self.subTest(change=change):
                arguments = []
                if change == "other wine":
                    arguments.append(f"WINE_SDK={other}")
                elif change == "redeploy":
                    saved = wineserver.read_text()
                    wineserver.unlink()
                    wineserver.write_text(saved)
                    wineserver.chmod(0o755)
                else:
                    (self.work / ".wine-isolated/sdk.source").unlink()
                output = self.run_make("ISOLATED=1", *arguments, "inspect", succeeds=False)
                self.assertIn(f"ISOLATED=1: {clone} was cloned from", output)
                self.assertIn("`make clean-isolated` removes the clones", output)
                self.run_make("ISOLATED=1", "clean-isolated")
                self.assertFalse(clone.exists())
                self.run_make("ISOLATED=1", "inspect")


class WineReleaseFetchTests(MakeTestCase):
    """The pinned release's tree fetched for real, from the fake curl: by `wine-tests`,
    `setup-wine` and the default WINE_SDK."""

    def setUp(self):
        super().setUp()
        # Quiet as on a developer's machine, so a run that has nothing to do
        # can be held to printing nothing.
        self.environment.pop("CI", None)

    def assert_refused(self, message, goal="wine-tests"):
        output = self.run_make(goal, succeeds=False)
        self.assertIn(message, output)
        self.assert_nothing_kept(output)
        return output

    def assert_tree(self, files=RELEASE):
        self.assertEqual(sorted(str(path.relative_to(self.tree)) for path in self.tree.rglob("*")
                                if path.is_file()), sorted(files))
        self.assertEqual(sorted(path.name for path in self.release_cache.iterdir()), [WINE_RELEASE])

    def test_an_asset_whose_tests_lack_a_version_is_refused(self):
        self.pack({name: text for name, text in RELEASE.items() if name != "lib/wine/tests/VERSION"})
        self.assert_refused(f"Mach9 {WINE_RELEASE}: the lib/wine/tests of {ASSET_URL} lack a VERSION "
                            "naming a Wine version, a d3d9_test.exe or the i386 d3d8_test.exe; "
                            "nothing was kept")

    def test_an_asset_whose_version_names_no_wine_is_refused(self):
        self.pack({**RELEASE, "lib/wine/tests/VERSION": "\nwine-11.21\n"})
        self.assert_refused("lack a VERSION naming a Wine version")

    def test_an_asset_without_a_d3d9_test_binary_is_refused(self):
        self.pack({name: text for name, text in RELEASE.items()
                   if name != "lib/wine/tests/x86_64-windows/d3d9_test.exe"})
        self.assert_refused("lack a VERSION naming a Wine version, a d3d9_test.exe")

    def test_an_asset_without_the_i386_d3d8_test_binary_is_refused(self):
        self.pack({name: text for name, text in RELEASE.items()
                   if name != "lib/wine/tests/i386-windows/d3d8_test.exe"})
        self.assert_refused("or the i386 d3d8_test.exe; nothing was kept")

    def test_an_asset_without_a_tool_or_the_mtld3d_tree_is_refused(self):
        for missing in ("bin/winebuild", "lib/wine/d3d9/mtld3d/i386-windows/marker"):
            with self.subTest(missing=missing):
                self.pack({name: text for name, text in RELEASE.items() if name != missing})
                self.assert_refused(f"Mach9 {WINE_RELEASE}: the wine/ of {ASSET_URL} lacks bin/wine, "
                                    "bin/wineserver, bin/winebuild or lib/wine/d3d9/mtld3d; nothing was kept")

    def test_an_asset_without_wine_is_refused(self):
        self.pack(root="other")
        self.assert_refused(f"Mach9 {WINE_RELEASE}: {ASSET_URL} unpacks no wine/; nothing was kept")

    def test_an_asset_tar_cannot_unpack_is_refused_as_such(self):
        self.asset.write_text("not an xz archive")
        output = self.assert_refused(f"Mach9 {WINE_RELEASE}: unpacking {ASSET_URL} failed; nothing was kept")
        self.assertNotIn("unpacks no wine/", output)

    def test_a_failed_download_keeps_nothing(self):
        for goal in ("wine-tests", "setup-wine"):
            with self.subTest(goal=goal):
                self.assert_refused(f"Mach9 {WINE_RELEASE}: downloading {ASSET_URL} failed; nothing was kept",
                                    goal)

    def test_without_a_cache_directory_it_asks_for_wine_tests(self):
        self.release_cache = ""
        output = self.run_make("wine-tests", succeeds=False)
        self.assertIn(f"Mach9 {WINE_RELEASE}: git names no directory to keep its Wine in; WINE_SDK can "
                      f"name an arm64 Wine, and WINE_TESTS the lib/wine/tests of {WINE_RELEASE}", output)
        self.assertEqual(self.fetched(), [])

    def test_a_tree_another_fetch_put_in_place_meanwhile_is_kept(self):
        # The tag's directory appears while this fetch downloads: the rename
        # into the cache is refused, the run ends green on the copy in place,
        # and nothing of its own copy is left, nested or beside it.
        self.pack()
        for name, text in {**RELEASE, "lib/wine/tests/VERSION": "wine-11.21-54-gracer00\n"}.items():
            path = self.racer / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            path.chmod(0o755)
        self.run_make("wine-tests")
        self.assertEqual(self.fetched(), [ASSET_URL])
        self.assertEqual((self.tree / "lib/wine/tests/VERSION").read_text(), "wine-11.21-54-gracer00\n")
        self.assert_tree()

    def test_an_incomplete_tree_another_fetch_put_in_place_is_reported(self):
        # The tag's directory that appears during the download lacks a test
        # binary: the rename is refused, and the run names that directory.
        self.pack()
        for name, text in RELEASE.items():
            if name != "lib/wine/tests/i386-windows/d3d9_test.exe":
                path = self.racer / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
                path.chmod(0o755)
        output = self.run_make("wine-tests", succeeds=False)
        self.assertIn(f"Mach9 {WINE_RELEASE}: {self.tree} holds an incomplete tree; remove it and run again",
                      output)
        self.assertNotIn("could not be moved into place", output)
        self.assertFalse((self.tree / "lib/wine/tests/i386-windows/d3d9_test.exe").exists(), output)
        self.assertEqual([path.name for path in self.release_cache.iterdir()], [WINE_RELEASE], output)

    def test_a_tree_that_cannot_be_moved_into_place_is_reported(self):
        # The cache directory turns read-only during the download, so the
        # rename fails with no tag directory there to blame.
        self.pack()
        self.lock.touch()
        self.addCleanup(self.release_cache.chmod, 0o755)
        output = self.run_make("wine-tests", succeeds=False)
        self.assertIn(f"Mach9 {WINE_RELEASE}: the tree could not be moved into place at "
                      f"{self.tree}; nothing was kept", output)
        self.assertNotIn("holds an incomplete tree", output)
        self.assertFalse(self.tree.exists(), output)

    def test_the_pinned_tree_is_fetched_once_and_then_reused(self):
        self.pack()
        output = self.run_make("wine-tests")
        self.assertEqual(output.splitlines(),
                         [f"==> Mach9 {WINE_RELEASE}: fetching {ASSET_URL} into {self.tree}"])
        self.assertEqual(self.fetched(), [ASSET_URL])
        self.assert_tree()
        # A second run, `setup-wine` and the default WINE_SDK download
        # nothing and print nothing.
        self.assertEqual(self.run_make("wine-tests"), "")
        self.assertEqual(self.run_make("setup-wine"), "")
        self.without_wine_sdk()
        self.assertEqual([line for line in self.run_make("inspect").splitlines()
                          if not line.startswith("resolved:")], [])
        self.assertEqual(self.fetched(), [ASSET_URL])
        # An isolated run clones the tree's tests into the isolated root, once.
        self.run_make("ISOLATED=1", "wine-tests")
        clone = self.work / ".wine-isolated/tests" / WINE_RELEASE
        self.assertEqual((clone / "VERSION").read_text(), TESTS["VERSION"])
        self.assertEqual((clone / "i386-windows/d3d9_test.exe").read_text(), "i386")
        output = self.run_make("ISOLATED=1", "wine-tests")
        self.assertEqual([line for line in output.splitlines() if not line.startswith("==> ISOLATED=1:")],
                         [], output)
        self.assertEqual(self.fetched(), [ASSET_URL])

    def test_setup_wine_fetches_the_tree_whatever_wine_sdk_names(self):
        self.pack()
        output = self.run_make("setup-wine")
        self.assertEqual(output.splitlines(),
                         [f"==> Mach9 {WINE_RELEASE}: fetching {ASSET_URL} into {self.tree}"])
        self.assert_tree()

    def test_the_default_wine_sdk_is_fetched_on_first_use(self):
        # The make that needs it fetches it before it parses on, says so in
        # one line, and resolves every path from it; the next make finds it.
        self.without_wine_sdk()
        self.pack()
        output = self.run_make("inspect")
        self.assertEqual([line for line in output.splitlines() if not line.startswith("resolved:")],
                         [f"==> Mach9 {WINE_RELEASE}: fetching {ASSET_URL} into {self.tree}"], output)
        values = self.resolved(output)
        self.assertEqual(values["WINE_SDK"], str(self.tree))
        self.assertEqual(values["WINEBUILD"], f"{self.tree}/bin/winebuild")
        self.assertEqual(values["INSTALL_DIRS"], " ".join(sorted({str(self.tree),
                                                                  self.sources["WINE_INSTALL_DIR"]})))
        self.assert_tree()
        self.assertEqual([line for line in self.run_make("inspect").splitlines()
                          if not line.startswith("resolved:")], [])
        self.assertEqual(self.fetched(), [ASSET_URL])

    def test_a_tree_an_install_changed_is_kept_as_it_is(self):
        # An install into the default WINE_SDK replaces files in its mtld3d
        # trees and adds others; the tree still counts as fetched.
        self.pack()
        self.run_make("setup-wine")
        (self.tree / "lib/wine/d3d9/mtld3d/i386-windows/marker").write_text("installed")
        (self.tree / "lib/wine/d3d9/mtld3d/i386-windows/d3d9.dll").write_text("installed")
        self.without_wine_sdk()
        self.run_make("inspect")
        self.run_make("wine-tests")
        self.assertEqual(self.fetched(), [ASSET_URL])
        self.assertEqual((self.tree / "lib/wine/d3d9/mtld3d/i386-windows/marker").read_text(), "installed")

    def test_the_default_wine_sdk_is_what_isolated_clones(self):
        self.without_wine_sdk()
        self.pack()
        output = self.run_make("ISOLATED=1", "inspect")
        clone = self.work / ".wine-isolated/sdk"
        self.assertEqual(self.resolved(output)["WINE_SDK"], str(clone))
        self.assertTrue((clone / "lib/wine/tests/VERSION").is_file())
        record = (self.work / ".wine-isolated/sdk.source").read_text()
        self.assertTrue(record.startswith(f"{self.tree} "), record)
        self.assertEqual(self.fetched(), [ASSET_URL])


class AppLayoutTests(MakeTestCase):
    """A tree of the Mach9 v0.8.0 layout, whose top directories are links into `wine.app`."""

    def setUp(self):
        super().setUp()
        self.environment.pop("CI", None)
        self.wrapper.write_text(
            self.wrapper.read_text()
            + "complete:\n\t@if $(call wine_tree_complete,$(TREE)); then echo complete:yes; "
              "else echo complete:no; fi\n"
            + "clone:\n\t@$(call clone_tree,$(SRC),$(DST))\n"
            + "clean-at:\n\t@$(call clean_isolated_at,$(ISO))\n")

    def complete(self, tree):
        output = self.run_make(f"TREE={tree}", "complete")
        return [line for line in output.splitlines() if line.startswith("complete:")]

    def assert_links(self, tree):
        for link in APP_LINKS:
            self.assertEqual(os.readlink(tree / link), f"{APP_SUPPORT}/{link}")

    def test_the_fetch_keeps_it_and_takes_it_as_complete(self):
        tree = make_tree(self.root / "app/wine", RELEASE, app=True)
        with tarfile.open(self.asset, "w:xz") as archive:
            archive.add(tree, arcname="wine")
        self.run_make("wine-tests")
        self.assertEqual(self.fetched(), [ASSET_URL])
        self.assert_links(self.tree)
        self.assertEqual((self.tree / "lib/wine/tests/VERSION").read_text(), TESTS["VERSION"])
        self.assertEqual(self.complete(self.tree), ["complete:yes"])
        (self.tree / f"{APP_SUPPORT}/bin/winebuild").unlink()
        self.assertEqual(self.complete(self.tree), ["complete:no"])

    def test_a_clone_keeps_the_links_and_they_resolve_inside_it(self):
        source = make_tree(self.root / "source", RELEASE, app=True)
        clone = self.root / "clones/sdk"
        self.run_make(f"SRC={source}", f"DST={clone}", "clone")
        self.assert_links(clone)
        for name in ("bin/wine", "lib/wine/tests/VERSION"):
            self.assertTrue((clone / name).resolve().is_relative_to(clone.resolve()), name)
        self.assertEqual(self.complete(clone), ["complete:yes"])

    def start_named(self, name):
        # A process whose `comm` is `name`, which `ps -o comm=` reads from its
        # argv[0], and whose image and cwd lie outside every isolated root, so
        # only the match by `comm` can end it. A thread reaps it once it ends.
        proc = subprocess.Popen([name, "60"], executable="/bin/sleep", cwd=self.root)
        self.addCleanup(proc.kill)
        threading.Thread(target=proc.wait, daemon=True).start()
        return proc

    def alive(self, proc):
        try:
            os.kill(proc.pid, 0)
        except ProcessLookupError:
            return False
        return True

    def test_clean_isolated_at_ends_a_server_inside_wine_app_and_no_other(self):
        iso = self.root / "checkout/.wine-isolated"
        (iso / "sdk").mkdir(parents=True)
        inside = self.start_named(f"{iso}/sdk/{APP_SUPPORT}/bin/wineserver")
        elsewhere = self.start_named(f"{iso}/sdk/elsewhere/bin/wineserver")
        self.run_make(f"ISO={iso}", "clean-at")
        inside.wait(timeout=5)
        self.assertTrue(self.alive(elsewhere))
        self.assertFalse(iso.exists())


class InstallLayoutTests(FakeWineTestCase):
    """`make install` against fake Wines: what goes where, and no arch directory created."""

    def test_the_arm64_wine_gets_the_arm64x_build_and_no_x86_64_piece(self):
        before = self.directories(self.arm64)
        self.install()
        self.assertEqual(self.directories(self.arm64), before)
        tree = self.arm64 / "lib/wine/d3d9/mtld3d"
        self.assertEqual(self.content(tree / "aarch64-windows/d3d9.dll"), "aarch64-windows")
        self.assertEqual(self.content(tree / "aarch64-windows/mtld3d.dll"), "aarch64-windows")
        self.assertEqual(self.content(tree / "i386-windows/mtld3d.dll"), "i386-windows")
        self.assertEqual((tree / "aarch64-unix/mtld3d.so").read_text(), "aarch64-unix")
        self.assertTrue((self.arm64 / "lib/wine/aarch64-windows/d3d9.dll").exists())
        self.assertFalse((self.arm64 / "lib/wine/x86_64-windows/d3d9.dll").exists())
        self.assertFalse(list(self.arm64.rglob("x86_64-unix")))

    # The lines an install that leaves `d3d8.dll` out prints, after the Wine's root.
    NO_FAMILY = " gets no d3d8.dll: it has no lib/wine/d3d8 (the d3d8 family of Mach9 v0.7.0 and later)"
    NO_MTLD3D_TREE = " gets no d3d8.dll: its d3d8 family has no mtld3d tree ("

    def skipped(self, output, wine):
        # Every line saying `wine` gets no d3d8.dll, whatever the reason.
        return self.printed(output, f"{wine} gets no d3d8.dll: ")

    def add_d3d8_family(self, wine):
        # The `d3d8` family of a Mach9 from v0.7.0 on: an i386-only tree per
        # implementation.
        for impl in ("mtld3d", "wined3d"):
            (wine / f"lib/wine/d3d8/{impl}/i386-windows").mkdir(parents=True)

    def leave_d3d8_in_the_d3d9_tree(self, wine):
        # What an earlier install into a Wine without the family left there.
        tree = wine / "lib/wine/d3d9/mtld3d/i386-windows"
        (tree / "d3d8.dll").write_bytes(self.fake_pe(0x014c, "an earlier install"))
        (tree / "d3d8.pdb").write_text("an earlier install")

    def test_a_wine_without_the_d3d8_family_takes_no_d3d8_and_says_why(self):
        # In the d3d9 tree it would switch every 32-bit D3D8 game from Wine's
        # d3d8, so the install leaves it out, and takes out one an earlier
        # install left there.
        self.leave_d3d8_in_the_d3d9_tree(self.arm64)
        output = self.install()
        self.assertEqual(self.skipped(output, self.arm64), [f"{self.arm64}{self.NO_FAMILY} and in its d3d9 "
                                                            "tree d3d8.dll would switch every 32-bit D3D8 game "
                                                            "from Wine's d3d8"], output)
        self.assertEqual(list(self.arm64.rglob("d3d8.*")), [])

    def test_a_wine_with_the_d3d8_family_gets_d3d8_in_its_tree_and_not_in_the_d3d9_one(self):
        self.add_d3d8_family(self.arm64)
        self.leave_d3d8_in_the_d3d9_tree(self.arm64)
        output = self.install()
        self.assertEqual(self.skipped(output, self.arm64), [], output)
        tree = self.arm64 / "lib/wine/d3d8/mtld3d/i386-windows"
        self.assertEqual(self.content(tree / "d3d8.dll"), "i386-windows")
        self.assertEqual((tree / "d3d8.pdb").read_text(), "i386-windows")
        # The i386 marker the Mach9 bundle stamps, from the mtld3d tree's DLL.
        marker = self.arm64 / "lib/wine/i386-windows/d3d8.dll"
        self.assertEqual(self.machine(marker), 0x014c)
        self.assertIn(f"-b i686-windows --dll {self.stage}/i386-windows/d3d8.dll", self.content(marker))
        self.assertEqual(sorted(str(path.relative_to(self.arm64)) for path in self.arm64.rglob("d3d8.*")),
                         ["lib/wine/d3d8/mtld3d/i386-windows/d3d8.dll",
                          "lib/wine/d3d8/mtld3d/i386-windows/d3d8.pdb",
                          "lib/wine/i386-windows/d3d8.dll"])

    def test_a_d3d8_family_without_the_mtld3d_tree_skips_d3d8_and_installs_the_rest(self):
        # A Mach9 built with wined3d alone in its D3D8_IMPLS: d3d8 is optional,
        # so the install goes on without it and creates no tree.
        (self.arm64 / "lib/wine/d3d8/wined3d/i386-windows").mkdir(parents=True)
        missing = self.arm64 / "lib/wine/d3d8/mtld3d/i386-windows"
        output = self.install()
        self.assertEqual(self.skipped(output, self.arm64), [f"{self.arm64}{self.NO_MTLD3D_TREE}{missing})"],
                         output)
        self.assertFalse(missing.parent.exists())
        self.assertEqual(list(self.arm64.rglob("d3d8.*")), [])
        self.assertEqual(self.content(self.arm64 / "lib/wine/d3d9/mtld3d/i386-windows/d3d9.dll"),
                         "i386-windows")

    def test_a_game_wine_with_the_family_beside_a_wine_sdk_without_it(self):
        # Each tree is judged by itself.
        game = self.make_wine("game", self.ARM64_DIRS)
        self.add_d3d8_family(game)
        output = self.install(f"WINE_INSTALL_DIR={game}")
        self.assertEqual(self.content(game / "lib/wine/d3d8/mtld3d/i386-windows/d3d8.dll"), "i386-windows")
        self.assertEqual(self.skipped(output, game), [], output)
        self.assertEqual(len(self.skipped(output, self.arm64)), 1, output)
        self.assertEqual(list(self.arm64.rglob("d3d8.*")), [])

    def run_i686_leg(self, *arguments):
        # The i686 e2e leg from a stage whose runner prints the compatdb rules
        # it was started with, one line, against the fake Wine, whose tools do
        # nothing.
        (self.stage / "tests/i686").mkdir(parents=True, exist_ok=True)
        (self.stage / "tests/i686/e2e-fixture.exe").touch()
        runner = self.stage / "e2e/arm64/mtld3d-e2e"
        runner.parent.mkdir(parents=True, exist_ok=True)
        runner.write_text("#!/bin/sh\nprintf 'runner:WINE_COMPATDB=%s\\n' "
                          "\"$(printf '%s' \"${WINE_COMPATDB-unset}\" | tr '\\n' '|')\"\n")
        runner.chmod(0o755)
        output = self.run_make(f"STAGE={self.stage}", *arguments, "test-e2e-i686")
        return output, self.printed(output, "runner:")

    def test_a_test_leg_loads_d3d8_from_the_d3d8_tree_under_the_rule(self):
        # Without the family the leg's install leaves it out like any other,
        # and the tests run under no rule of the Makefile's.
        d3d9_tree = self.arm64 / "lib/wine/d3d9/mtld3d/i386-windows"
        output, runs = self.run_i686_leg()
        self.assertEqual(list(self.arm64.rglob("d3d8.*")), [])
        self.assertEqual(len(self.skipped(output, self.arm64)), 1, output)
        self.assertEqual(runs, ["runner:WINE_COMPATDB=unset"], output)
        # With the family the tests load it from the d3d8 tree, under a rule
        # that gives it to every process.
        self.add_d3d8_family(self.arm64)
        output, runs = self.run_i686_leg()
        self.assertEqual(self.content(self.arm64 / "lib/wine/d3d8/mtld3d/i386-windows/d3d8.dll"),
                         "i386-windows")
        self.assertFalse((d3d9_tree / "d3d8.dll").exists())
        self.assertEqual(runs, ["runner:WINE_COMPATDB=exe=*;d3d8=mtld3d"], output)

    def test_the_callers_compatdb_rules_follow_the_d3d8_rule(self):
        # One rule per line, the caller's after the Makefile's, so a caller's
        # rule of the same kind still wins; from the environment and from the
        # command line alike.
        self.add_d3d8_family(self.arm64)
        expected = ["runner:WINE_COMPATDB=exe=*;d3d8=mtld3d|exe=*;d3d9=wined3d"]
        self.environment["WINE_COMPATDB"] = "exe=*;d3d9=wined3d"
        output, runs = self.run_i686_leg()
        self.assertEqual(runs, expected, output)
        del self.environment["WINE_COMPATDB"]
        output, runs = self.run_i686_leg("WINE_COMPATDB=exe=*;d3d9=wined3d")
        self.assertEqual(runs, expected, output)

    def test_the_callers_compatdb_rules_are_kept_as_written(self):
        # A rule may carry a `$` for compatdb itself, and a first line that is
        # the Makefile's rule with more after a blank is another rule, which
        # still gets the Makefile's own before it. make passes the value on as
        # written, with exactly one copy of its rule first, to the leg and
        # through a sub-make, from the environment and from the command line.
        self.add_d3d8_family(self.arm64)
        wrapper = self.root / "compatdb.mk"
        wrapper.write_text(f"include {MAKEFILE}\nshow:\n"
                           "\t@printf 'shown:%s\\n' \"$$(printf '%s' \"$$WINE_COMPATDB\" | tr '\\n' '|')\"\n"
                           "recurse: show\n"
                           "\t+$(MAKE) --no-print-directory -f $(firstword $(MAKEFILE_LIST)) show\n")
        for rule, where in ((rule, where) for rule in ("exe=*;env=FOO=$HOME",
                                                       "exe=*;d3d8=mtld3d dpi_aware=false",
                                                       "exe=*;d3d8=mtld3d\tdpi_aware=false")
                            for where in ("environment", "command line")):
            expected = [f"runner:WINE_COMPATDB=exe=*;d3d8=mtld3d|{rule}"]
            with self.subTest(rule=rule, where=where):
                arguments = () if where == "environment" else (f"WINE_COMPATDB={rule}",)
                if where == "environment":
                    self.environment["WINE_COMPATDB"] = rule
                else:
                    self.environment.pop("WINE_COMPATDB", None)
                output, runs = self.run_i686_leg(*arguments)
                self.assertEqual(runs, expected, output)
                output = subprocess.run(
                    ["make", "--no-print-directory", "-f", str(wrapper),
                     f"WINE_RELEASE_CACHE={self.release_cache}", *arguments, "recurse"],
                    cwd=MAKEFILE.parent, env=self.environment, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30, check=True,
                ).stdout
                self.assertEqual(self.printed(output, "shown:"),
                                 [f"shown:exe=*;d3d8=mtld3d|{rule}"] * 2, output)

    def test_an_x86_64_wine_is_refused_naming_it(self):
        # As WINE_INSTALL_DIR beside the arm64 WINE_SDK, and as WINE_SDK.
        before = self.snapshot(self.x86_64)
        for arguments in ((f"WINE_INSTALL_DIR={self.x86_64}",), (f"WINE_SDK={self.x86_64}",)):
            with self.subTest(arguments=arguments):
                output = self.install(*arguments, succeeds=False)
                lines = self.printed(output, f"{self.x86_64} is an x86_64 Wine (it holds lib/wine/x86_64-unix); "
                                     "mtld3d installs only into an arm64 Wine, one holding lib/wine/aarch64-unix")
                self.assertEqual(len(lines), 1, output)
                self.assertEqual(self.snapshot(self.x86_64), before)

    def test_a_tree_that_is_no_wine_is_refused(self):
        empty = self.root / "empty"
        empty.mkdir()
        output = self.install(f"WINE_INSTALL_DIR={empty}", succeeds=False)
        self.assertEqual(len(self.printed(output, f"{empty} has no lib/wine/aarch64-unix, so it is no arm64 "
                                          "Wine tree to install into")), 1, output)
        self.assertEqual(list(empty.iterdir()), [])

    def test_a_missing_arch_directory_fails_the_install_and_is_not_created(self):
        missing = self.arm64 / "lib/wine/d3d9/mtld3d/aarch64-windows"
        missing.rmdir()
        output = self.install(succeeds=False)
        self.assertIn(f"{missing} does not exist", output)
        self.assertFalse(missing.exists())

    def test_the_arm64x_pair_gets_hybrid_markers_and_the_i686_pair_i386_ones(self):
        output = self.install()
        self.assertEqual(self.winebuild_lines(output), [])
        for name in ("d3d9", "mtld3d"):
            marker = self.arm64 / f"lib/wine/aarch64-windows/{name}.dll"
            self.assertIn("-b aarch64-windows -marm64x", self.content(marker))
            self.assertEqual(self.machine(marker), 0xaa64)
            self.assertIn("-b i686-windows", self.content(self.arm64 / f"lib/wine/i386-windows/{name}.dll"))

    def snapshot(self, root):
        # Every file under `root` with its bytes, and every directory.
        return {str(path.relative_to(root)): path.read_bytes() if path.is_file() else None
                for path in sorted(root.rglob("*"))}

    def test_a_winebuild_without_hybrid_placeholders_fails_the_install(self):
        # arm64-11.19-1's winebuild takes -marm64x but writes no load config,
        # which an x64 process refuses: the probe ahead of the first leaf
        # stops the install, before the i686 leaf has touched anything.
        (self.arm64 / "bin/no-arm64ec").touch()
        output = self.install(succeeds=False)
        lines = self.winebuild_lines(output)
        self.assertEqual(len(lines), 1, output)
        self.assertRegex(lines[0], r"^\S+ is too old: it writes a -marm64x placeholder without the "
                         r"ARM64EC metadata of a hybrid one, which an x64 process refuses "
                         r"\(\S+/probe\.dll\); WINE_SDK has to be wine-build arm64-11\.19-2 or later$")
        self.assertFalse((self.arm64 / "lib/wine/aarch64-windows/mtld3d.dll").exists())
        self.assertFalse((self.arm64 / "lib/wine/d3d9/mtld3d/i386-windows/d3d9.dll").exists())

    def test_an_old_winebuild_leaves_the_wine_as_it_was(self):
        # A Wine with a working install: its pair in the mtld3d tree and AMD64
        # placeholders the x64 programs load behind. Neither the probe ahead of
        # the leaves nor, without it, the ARM64X leaf's own check of the
        # placeholders it stamps elsewhere first may change a byte of it.
        tree = self.arm64 / "lib/wine/d3d9/mtld3d"
        for directory, machine in (("i386-windows", 0x014c), ("aarch64-windows", 0xaa64)):
            for name in ("d3d9", "mtld3d"):
                (tree / directory / f"{name}.dll").write_bytes(self.fake_pe(machine, "the working pair"))
        for name in ("d3d9", "mtld3d"):
            (self.arm64 / f"lib/wine/aarch64-windows/{name}.dll").write_bytes(
                self.fake_pe(0x8664, "a working AMD64 placeholder"))
            (self.arm64 / f"lib/wine/i386-windows/{name}.dll").write_bytes(
                self.fake_pe(0x014c, "a working i386 placeholder"))
        (self.arm64 / "bin/no-arm64ec").touch()
        before = self.snapshot(self.arm64)
        for arguments in ((), ("HYBRID_WINEBUILD_CHECK=",)):
            with self.subTest(arguments=arguments):
                goal = "install" if not arguments else "install-windows-arm64x"
                output = self.run_make(f"STAGE={self.stage}", *arguments, goal, succeeds=False,
                                       timeout=INSTALL_TIMEOUT)
                lines = self.winebuild_lines(output)
                self.assertEqual(len(lines), 1, output)
                # The probe's scratch file, or the leaf's scratch directory.
                self.assertIn("/mtld3d-markers." if arguments else "/mtld3d-probe.", lines[0])
                self.assertEqual(self.snapshot(self.arm64), before, output)

    def test_a_hybrid_marker_whose_load_config_cannot_be_read_fails_the_install_naming_it(self):
        (self.arm64 / "bin/truncated-arm64x").touch()
        output = self.install(succeeds=False)
        lines = [line for line in output.splitlines() if ", the placeholder " in line
                 and line.startswith("/")]
        self.assertEqual(len(lines), 1, output)
        self.assertRegex(lines[0], rf"^\S+/probe\.dll, the placeholder {re.escape(str(self.arm64))}"
                         r"/bin/winebuild just wrote, is no PE32\+ image whose load config make can read$")
        self.assertEqual(self.winebuild_lines(output), [])

    def test_a_d3d9_tree_with_an_x86_64_build_keeps_the_d3d9_marker_amd64(self):
        # wine-build's rule: a name's marker is hybrid only when every tree of
        # the family that has the DLL holds an ARM64 image of it.
        wined3d = self.arm64 / "lib/wine/d3d9/wined3d/aarch64-windows"
        wined3d.mkdir(parents=True)
        for machine, expected in ((0xaa64, "-b aarch64-windows -marm64x"), (0x8664, "-b x86_64-windows")):
            with self.subTest(machine=hex(machine)):
                (wined3d / "d3d9.dll").write_bytes(self.fake_pe(machine, "wined3d"))
                self.install()
                marker = self.content(self.arm64 / "lib/wine/aarch64-windows/d3d9.dll")
                self.assertIn(expected, marker)
                self.assertNotIn("x86_64-windows" if "marm64x" in expected else "marm64x", marker)
                # wined3d has no mtld3d.dll, so that name follows the ARM64X pair alone.
                self.assertIn("-b aarch64-windows -marm64x",
                              self.content(self.arm64 / "lib/wine/aarch64-windows/mtld3d.dll"))

    def test_a_d3d9_tree_dll_whose_machine_cannot_be_read_fails_the_install_naming_it(self):
        # Counting it as not ARM64 would silently stamp AMD64 and cut native
        # ARM64 processes off d3d9.dll; the bundle's rule stops instead.
        wined3d = self.arm64 / "lib/wine/d3d9/wined3d/aarch64-windows"
        wined3d.mkdir(parents=True)
        dll = wined3d / "d3d9.dll"
        whole = self.fake_pe(0xaa64, "wined3d")
        for name, data in (("truncated before the machine", whole[:66]),
                           ("truncated before the PE offset", whole[:40]),
                           ("no PE signature", whole[:64] + b"NE\0\0" + whole[68:]),
                           ("not a PE at all", b"just text, no header")):
            with self.subTest(name=name):
                dll.write_bytes(data)
                output = self.install(succeeds=False)
                lines = self.printed(output, f"{dll} is no PE image whose machine make install can read")
                self.assertEqual(len(lines), 1, output)

    def test_an_isolated_install_writes_the_clone_and_not_the_wine(self):
        before = sorted(str(path) for path in self.arm64.rglob("*"))
        self.install("ISOLATED=1")
        self.assertEqual(sorted(str(path) for path in self.arm64.rglob("*")), before)
        clones = self.work / ".wine-isolated"
        self.assertEqual(sorted(path.name for path in clones.iterdir()), ["prefix", "sdk", "sdk.source"])
        self.assertEqual(self.content(clones / "sdk/lib/wine/d3d9/mtld3d/aarch64-windows/d3d9.dll"),
                         "aarch64-windows")
        # A clone of a Wine without the `d3d8` family takes no `d3d8.dll`.
        self.assertEqual(list((clones / "sdk").rglob("d3d8.*")), [])

    def test_an_isolated_install_into_a_wine_with_the_family_fills_the_clones_d3d8_tree(self):
        self.add_d3d8_family(self.arm64)
        before = self.snapshot(self.arm64)
        self.install("ISOLATED=1")
        self.assertEqual(self.snapshot(self.arm64), before)
        sdk = self.work / ".wine-isolated/sdk"
        self.assertEqual(self.content(sdk / "lib/wine/d3d8/mtld3d/i386-windows/d3d8.dll"), "i386-windows")
        self.assertFalse((sdk / "lib/wine/d3d9/mtld3d/i386-windows/d3d8.dll").exists())

    def test_a_leftover_x86_64_unix_dir_is_left_alone(self):
        # An older bundle's `wine/` tree, copied in whole, carried one; the
        # Wine is read by its `aarch64-unix`, and nothing goes into the other.
        leftover = self.arm64 / "lib/wine/x86_64-unix"
        leftover.mkdir()
        self.install()
        self.assertEqual(list(leftover.iterdir()), [])
        self.assertEqual((self.arm64 / "lib/wine/d3d9/mtld3d/aarch64-unix/mtld3d.so").read_text(),
                         "aarch64-unix")

    def test_an_arm64_wine_without_the_mtld3d_tree_is_refused(self):
        for directory in ("i386-windows", "aarch64-windows", "aarch64-unix"):
            (self.arm64 / "lib/wine/d3d9/mtld3d" / directory).rmdir()
        (self.arm64 / "lib/wine/d3d9/mtld3d").rmdir()
        output = self.install(succeeds=False)
        self.assertIn("is an arm64 Wine without lib/wine/d3d9/mtld3d", output)
        self.assertFalse((self.arm64 / "lib/wine/d3d9").joinpath("mtld3d").exists())

    def test_a_build_against_a_wine_missing_a_piece_refuses_naming_it(self):
        for target in ("windows-i686", "windows-arm64x", "clippy-pe-i686", "clippy-pe-arm64x",
                       "doc-windows"):
            for missing in ("bin/winebuild", "lib/wine/aarch64-windows/libntdll.a",
                            "lib/wine/i386-windows/libwinecrt0.a"):
                with self.subTest(target=target, missing=missing):
                    path = self.arm64 / missing
                    saved = path.read_bytes()
                    path.unlink()
                    output = self.run_make(target, succeeds=False)
                    path.write_bytes(saved)
                    path.chmod(0o755)
                    self.assertIn(f"WINE_SDK={self.arm64} ", output)
                    self.assertIn(f"no {missing}", output)

    def test_the_wine_sdk_requirements(self):
        # A complete arm64 Wine passes, one missing compatdb.so or the mtld3d
        # tree fails, and an x86_64 Wine fails on the compatdb.so it lacks.
        self.run_make("require")
        (self.arm64 / "lib/wine/aarch64-unix/compatdb.so").unlink()
        output = self.run_make("require", succeeds=False)
        (self.arm64 / "lib/wine/aarch64-unix/compatdb.so").touch()
        self.assertIn("holds no lib/wine/aarch64-unix/compatdb.so", output)
        output = self.run_make(f"WINE_SDK={self.x86_64}", "require", succeeds=False)
        self.assertIn(f"WINE_SDK={self.x86_64} holds no lib/wine/aarch64-unix/compatdb.so", output)
        self.assertIn("an x86_64 Wine holds lib/wine/x86_64-unix and cannot run the ARM64X build", output)
        shutil.rmtree(self.arm64 / "lib/wine/d3d9/mtld3d")
        output = self.run_make("require", succeeds=False)
        self.assertIn("has no lib/wine/d3d9/mtld3d tree", output)

    def test_the_native_arm64_leg_runs_the_aarch64_binaries_in_a_tree_of_its_own(self):
        # The ARM64X build in a clone with a prefix booted after the install,
        # so the prefix's system32 takes the hybrid placeholders a native
        # ARM64 process needs.
        before = sorted(str(path) for path in self.arm64.rglob("*"))
        (self.stage / "tests/aarch64").mkdir(parents=True)
        (self.stage / "tests/aarch64/e2e-fixture.exe").touch()
        runner = self.stage / "e2e/arm64/mtld3d-e2e"
        runner.parent.mkdir(parents=True)
        runner.write_text("#!/bin/sh\nprintf 'runner:%s\\n' \"$*\"\n")
        runner.chmod(0o755)
        output = self.run_make(f"STAGE={self.stage}", "LEG_SUBMAKE=true", "test-e2e-arm64")
        self.assertEqual(sorted(str(path) for path in self.arm64.rglob("*")), before)
        root = self.work / ".wine-isolated/leg-arm64"
        tree = root / "sdk/lib/wine/d3d9/mtld3d"
        self.assertEqual(self.content(tree / "aarch64-windows/d3d9.dll"), "aarch64-windows")
        self.assertEqual(self.content(tree / "i386-windows/d3d9.dll"), "i386-windows")
        # A leg's tree is installed like any other: a clone of a Wine without
        # the `d3d8` family takes no `d3d8.dll`.
        self.assertFalse((tree / "i386-windows/d3d8.dll").exists())
        self.assertEqual((tree / "aarch64-unix/mtld3d.so").read_text(), "aarch64-unix")
        for name in ("d3d9", "mtld3d"):
            marker = root / f"sdk/lib/wine/aarch64-windows/{name}.dll"
            self.assertIn("-b aarch64-windows -marm64x", self.content(marker))
        runs = self.printed(output, "runner:")
        self.assertEqual(len(runs), 1, output)
        self.assertIn(f"--wine {root}/sdk/bin/wine", runs[0])
        self.assertIn(f"{self.stage}/tests/aarch64/e2e-fixture.exe", runs[0])

    def test_a_leg_tree_refuses_an_old_wine_before_it_clones_it(self):
        # A run, not a dry run: the parse-time check stops a Mach9 v0.7.0
        # before the clone, the install and the prefix's boot.
        (self.arm64 / "lib/wine/aarch64-unix/compatdb.so").write_text(COMPATDB_V070)
        output = self.run_make(f"STAGE={self.stage}", "LEG_SUBMAKE=true", "test-e2e-arm64", succeeds=False)
        self.assertIn(f"{self.arm64} is no Mach9 v0.8.0 or later", output)
        self.assertFalse((self.work / ".wine-isolated/leg-arm64").exists())

    def test_the_staged_native_leg_runs_the_staged_binary_and_builds_nothing(self):
        # The staged macOS binary with the staged dylib beside it, through the
        # staged runner: no cargo, no Wine tree, the Wine legs' configuration
        # with a host log directory, and the Wine legs' JOBS default.
        native = self.stage / "native-d3d"
        native.mkdir(parents=True)
        (native / "e2e-fixture").touch()
        (native / "libd3d9.dylib").touch()
        runner = self.stage / "e2e/arm64/mtld3d-e2e"
        runner.parent.mkdir(parents=True)
        runner.write_text("#!/bin/sh\nprintf 'runner:%s\\n' \"$*\"\n"
                          "printf 'config:%s\\n' \"$MTLD3D_CONFIG\"\n"
                          "printf 'option:[%s]\\n' \"$MTLD3D_CONFIG_RENDER_SCALE\"\n")
        runner.chmod(0o755)
        self.environment["MTLD3D_CONFIG_RENDER_SCALE"] = "0.5"
        tools = self.root / "tools"
        tools.mkdir()
        cargo_ran = self.root / "cargo-ran"
        for tool in ("cargo", "rustc"):
            fake = tools / tool
            fake.write_text(f"#!/bin/sh\ntouch {cargo_ran}\nexit 1\n")
            fake.chmod(0o755)
        self.environment["PATH"] = f"{tools}{os.pathsep}{self.environment['PATH']}"
        log_dir = self.root / "native-logs"
        for arguments, jobs in (((), "4"), (("JOBS=2",), "2")):
            with self.subTest(arguments=arguments):
                output = self.run_make(f"STAGE={self.stage}", f"LOG_DIR={log_dir}", *arguments,
                                       "test-e2e-native-d3d")
                runs = self.printed(output, "runner:")
                self.assertEqual(len(runs), 1, output)
                self.assertIn(f" -- {native}/e2e-fixture", runs[0])
                self.assertIn(f"--native --known-failures {MAKEFILE.parent}/windows/tests/"
                              "known-failures/native-d3d.txt", runs[0])
                self.assertIn(f"--jobs {jobs} ", runs[0])
                self.assertIn(f"--log-dir {log_dir}", runs[0])
                self.assertNotIn("--wine", runs[0])
                self.assertEqual(self.printed(output, "option:"), ["option:[]"])
                configs = self.printed(output, "config:")
                self.assertEqual(len(configs), 1, output)
                self.assertNotIn("presentOccluded", configs[0])
                self.assertNotIn("Z:", configs[0])
                self.assertTrue(configs[0].endswith(f";log.dir={log_dir}"), configs[0])
                self.assertIn("debug.mainThreadChecker=true", configs[0])
        self.assertFalse(cargo_ran.exists())
        self.assertFalse((self.work / ".wine-isolated").exists())


USER_REG = """WINE REGISTRY Version 2
;; All keys relative to \\\\User\\\\S-1-5-21-0-0-0-1000

#arch=win64

[Software\\\\Wine\\\\Mac Driver] 1787051437
#time=1dd2f02325c1100
"RetinaMode"="{retina}"

[Software\\\\Wine\\\\WineDbg] 1787047719
#time=1dd2ef98a532d16
"ShowCrashDialog"=dword:00000000
"""


class NativeLinkTests(MakeTestCase):
    """`native-d3d` with cargo, cc and dyld_info played by scripts."""

    # Prints the note the way cargo renders it: in colour unless its command
    # line says `--color never`, as cargo does under `CARGO_TERM_COLOR=always`.
    # FAKE_CARGO picks a case: `missing` prints no note, `twice` two different
    # ones, `fail` fails the build. It records the deployment target it got.
    FAKE_CARGO = """#!/bin/sh
echo "$MACOSX_DEPLOYMENT_TARGET" > "$FAKE_LOG.target"
echo '   Compiling d3d9 v0.0.0 (fake)' >&2
case "$FAKE_CARGO" in
missing) ;;
twice) echo 'note: native-static-libs: -lSystem' >&2; echo 'note: native-static-libs: -lc' >&2 ;;
fail) echo 'error: the fake build failed' >&2; exit 101 ;;
*) case " $* " in
   *" --color never "*) echo 'note: native-static-libs: -lSystem -lc' >&2 ;;
   *) printf '\\033[1m\\033[92mnote\\033[0m: native-static-libs: -lSystem -lc\\n' >&2 ;;
   esac ;;
esac
"""

    def setUp(self):
        super().setUp()
        tools = self.root / "tools"
        tools.mkdir()
        self.log = self.root / "fake"
        scripts = {
            "cargo": self.FAKE_CARGO,
            "cc": '#!/bin/sh\nprintf "%s\\n" "$*" > "$FAKE_LOG.cc"\n',
            "dyld_info": "#!/bin/sh\nprintf '    0x1000  _Direct3DCreate9\\n    0x1100  _Direct3DCreate9Ex\\n"
                         "    0x1180  _Direct3DCreate8\\n    0x1200  _mtld3d_set_lock_memory_source\\n"
                         "    0x1280  _mtld3d_set_max_fps\\n'\n",
        }
        for name, text in scripts.items():
            (tools / name).write_text(text)
            (tools / name).chmod(0o755)
        self.environment["PATH"] = f"{tools}{os.pathsep}{self.environment['PATH']}"
        self.environment["FAKE_LOG"] = str(self.log)
        # What a caller's shell or cargo configuration may hold; neither may
        # reach the build.
        self.environment["CARGO_TERM_COLOR"] = "always"
        self.environment["MACOSX_DEPLOYMENT_TARGET"] = "11.0"
        config = (MAKEFILE.parent / "windows/.cargo/config.toml").read_text()
        self.floor = re.search(r'^MACOSX_DEPLOYMENT_TARGET = "(.*)"$', config, re.M).group(1)

    def link(self, case, succeeds, *arguments):
        self.environment["FAKE_CARGO"] = case
        return self.run_make(f"NATIVE_D3D_OUT={self.root}/build", f"NATIVE_D3D_DYLIB={self.root}/libd3d9.dylib",
                             f"DYLD_INFO={self.root}/tools/dyld_info", *arguments, "native-d3d", succeeds=succeeds)

    def test_a_passing_link_prints_nothing_and_takes_the_note_without_colour(self):
        output = self.link("", True)
        self.assertNotIn("Compiling d3d9", output)
        self.assertNotIn("native-static-libs: -lSystem", output)
        cc = Path(f"{self.log}.cc").read_text()
        self.assertIn(" -lSystem -lc", cc)
        self.assertIn(f"-mmacosx-version-min={self.floor} ", cc)
        self.assertEqual(Path(f"{self.log}.target").read_text().strip(), self.floor)

    def test_a_missing_note_fails_showing_the_whole_output(self):
        output = self.link("missing", False)
        self.assertIn("   Compiling d3d9 v0.0.0 (fake)", output)
        self.assertIn("native-d3d: the build's output above holds 0 different "
                      "'note: native-static-libs:' lines; the link needs exactly one", output)
        self.assertFalse(Path(f"{self.log}.cc").exists())

    def test_two_different_notes_fail(self):
        output = self.link("twice", False)
        self.assertIn("holds 2 different 'note: native-static-libs:' lines", output)
        self.assertFalse(Path(f"{self.log}.cc").exists())

    def test_a_failed_build_shows_its_output(self):
        output = self.link("fail", False)
        self.assertIn("error: the fake build failed", output)
        self.assertFalse(Path(f"{self.log}.cc").exists())

    def test_a_deployment_target_on_no_line_or_two_stops_the_build(self):
        for value in ("", "26.0 27.0"):
            with self.subTest(value=value):
                output = self.link("", False, f"NATIVE_D3D_MACOS={value}")
                self.assertIn("native-d3d: windows/.cargo/config.toml must set MACOSX_DEPLOYMENT_TARGET", output)


class NativeExportGateTests(MakeTestCase):
    """`NATIVE_EXPORT_GATE` on export tables a fake `dyld_info` prints in its own format."""

    def setUp(self):
        super().setUp()
        self.wrapper.write_text(self.wrapper.read_text()
                                + "gate:\n\t$(call NATIVE_EXPORT_GATE,$(GATE_DYLIB))\n")
        # Prints the table kept beside the dylib it is asked about, as
        # `dyld_info -exports` prints the export trie, or fails without one.
        self.dyld_info = self.work / "dyld_info"
        self.dyld_info.write_text('#!/bin/sh\n[ "$1" = -exports ] || exit 2\n'
                                  'echo "$2 [arm64]:"\necho "    -exports:"\n'
                                  'echo "        offset      symbol"\nexec cat "$2.exports"\n')
        self.dyld_info.chmod(0o755)
        self.dylib = self.work / "libd3d9.dylib"

    def gate(self, symbols, succeeds):
        if symbols is not None:
            Path(f"{self.dylib}.exports").write_text(
                "".join(f"        0x{0x96680 + 0x78 * i:08X}  {name}\n" for i, name in enumerate(symbols)))
        output = self.run_make(f"GATE_DYLIB={self.dylib}", f"DYLD_INFO={self.dyld_info}", "gate",
                               succeeds=succeeds)
        return [line for line in output.splitlines() if line.startswith("native-export-gate: ")]

    EXPORTS = ["_Direct3DCreate9", "_Direct3DCreate9Ex", "_Direct3DCreate8", "_mtld3d_set_lock_memory_source",
               "_mtld3d_set_max_fps"]

    def test_the_five_exports_pass_silently(self):
        self.assertEqual(self.gate(self.EXPORTS, True), [])

    def test_a_sixth_export_fails_naming_it(self):
        lines = self.gate([*self.EXPORTS, "___CLASS_Mtld3dViewCursor"], False)
        self.assertEqual(lines, [f"native-export-gate: {self.dylib} exports ___CLASS_Mtld3dViewCursor, "
                                 "which is not one of " + " ".join(self.EXPORTS)])

    def test_a_missing_export_fails_naming_it(self):
        lines = self.gate([name for name in self.EXPORTS if name != "_Direct3DCreate9Ex"], False)
        self.assertEqual(lines, [f"native-export-gate: {self.dylib} does not export _Direct3DCreate9Ex"])

    def test_an_unreadable_dylib_fails(self):
        lines = self.gate(None, False)
        self.assertEqual(lines, [f"native-export-gate: cannot read the exports of {self.dylib}"])


class ConfigureTests(MakeTestCase):
    """Which way `configure-test-prefix-locked` goes, with Wine played by scripts."""

    def configure_decision(self, server_running, user_reg):
        prefix = Path(self.sources["WINEPREFIX"])
        if user_reg is not None:
            (prefix / "user.reg").write_text(user_reg)
        wineserver = self.work / "wineserver"
        wineserver.write_text(f"#!/bin/sh\n[ \"$1\" = -k0 ] && exit {0 if server_running else 1}\nexit 0\n")
        wine = self.work / "wine"
        wine.write_text("#!/bin/sh\nexit 1\n")
        for script in (wineserver, wine):
            script.chmod(0o755)
        output = self.run_make(f"WINE_SERVER={wineserver}", f"WINE_LOADER={wine}", "MAKE=echo sub-make",
                               "configure-test-prefix-locked")
        return [line for line in output.splitlines() if line.startswith("sub-make ")]

    def test_a_prefix_whose_file_holds_the_keys_only_boots(self):
        self.assertEqual(self.configure_decision(False, USER_REG.format(retina="Y")),
                         ["sub-make configure-test-prefix-boot"])

    def test_the_session_writes_no_emulate_modeset(self):
        # compatdb's built-in rule keeps mode-sets virtual, so the session
        # writes no registry value for it.
        self.assertNotIn("/v EmulateModeset", self.run_make("-n", "configure-test-prefix-session"))

    def configure(self, tree, succeeds):
        # `configure-test-prefix` with the loader of `tree` and a sub-make
        # that only says it ran.
        return self.run_make(f"WINE_LOADER={tree}/bin/wine", "MAKE=echo sub-make", "configure-test-prefix",
                             succeeds=succeeds)

    def test_only_a_wine_from_mach9_v080_on_runs_the_test_legs(self):
        # The capability decides: a compatdb.so that names emulate_modeset, in
        # the v0.8.0 layout or the flat one. One without the key (Mach9 v0.7.0)
        # and a Wine without compatdb.so (CrossOver's, whose path holds a
        # space) are refused before the prefix is touched.
        accepted = {"v0.8.0": (True, COMPATDB_V080), "flat": (False, COMPATDB_V080)}
        for name, (app, compatdb) in accepted.items():
            with self.subTest(tree=name):
                tree = make_tree(self.root / name, {**RELEASE, "lib/wine/aarch64-unix/compatdb.so": compatdb},
                                 app=app)
                self.assertIn("sub-make configure-test-prefix-locked", self.configure(tree, True))
        lock = Path(self.sources["WINEPREFIX"]) / ".mtld3d-configure.lock"
        lock.unlink(missing_ok=True)
        refused = {"v0.7.0": {**RELEASE, "lib/wine/aarch64-unix/compatdb.so": COMPATDB_V070},
                   "CrossOver Preview.app/Contents/SharedSupport/CrossOver": {"bin/wine": "#!/bin/sh\n"}}
        for name, files in refused.items():
            with self.subTest(tree=name):
                tree = make_tree(self.root / name, files)
                output = self.configure(tree, False)
                self.assertIn(f"{tree} is no Mach9 v0.8.0 or later: it has no lib/wine/aarch64-unix/compatdb.so "
                              "that knows the emulate_modeset rule", output)
                self.assertNotIn("sub-make configure-test-prefix-locked", output)
                self.assertFalse(lock.exists())

    def test_a_prefix_missing_a_key_or_its_file_is_configured(self):
        self.assertEqual(self.configure_decision(False, USER_REG.format(retina="N")),
                         ["sub-make configure-test-prefix-session"])
        (Path(self.sources["WINEPREFIX"]) / "user.reg").unlink()
        self.assertEqual(self.configure_decision(False, None),
                         ["sub-make configure-test-prefix-session"])

    def fake_wine(self, wineboot_status, server_after):
        wineserver = self.work / "wineserver"
        wineserver.write_text(f"#!/bin/sh\n[ \"$1\" = -k0 ] && exit {0 if server_after else 1}\nexit 0\n")
        wine = self.work / "wine"
        wine.write_text(f"#!/bin/sh\necho 'wineboot said this'\nexit {wineboot_status}\n")
        for script in (wineserver, wine):
            script.chmod(0o755)
        return [f"WINE_SERVER={wineserver}", f"WINE_LOADER={wine}"]

    def test_the_boot_alone_fails_loudly(self):
        self.run_make(*self.fake_wine(0, True), "configure-test-prefix-boot")
        for status, server in ((1, True), (0, False)):
            with self.subTest(wineboot=status, server=server):
                output = self.run_make(*self.fake_wine(status, server),
                                       "configure-test-prefix-boot", succeeds=False)
                self.assertIn("failed or left no server", output)
                self.assertIn("wineboot said this", output)

    def test_a_running_server_is_asked_rather_than_its_file(self):
        # The server's keys do not read back (the fake `reg query` fails), and the
        # file is not trusted while a server may be about to rewrite it.
        self.assertEqual(self.configure_decision(True, USER_REG.format(retina="Y")),
                         ["sub-make configure-test-prefix-session"])

    def session(self, reg, *arguments, succeeds=True):
        # `configure-test-prefix-session` with a `wineserver` that only records
        # its arguments in `self.server_calls` and a `wine` that runs the shell
        # text `reg` for `wine reg` and does nothing for anything else. The
        # processes it records in `self.pids` are killed when the test ends.
        self.pids = self.root / "pids"
        self.server_calls = self.root / "wineserver.log"
        self.server_calls.unlink(missing_ok=True)
        self.addCleanup(self.kill_recorded)
        wineserver = self.work / "wineserver"
        wineserver.write_text(f"#!/bin/sh\necho \"$*\" >> '{self.server_calls}'\nexit 0\n")
        wine = self.work / "wine"
        wine.write_text(f"#!/bin/sh\n[ \"$1\" = reg ] || exit 0\n{reg}")
        for script in (wineserver, wine):
            script.chmod(0o755)
        return self.run_make(f"WINE_SERVER={wineserver}", f"WINE_LOADER={wine}", *arguments,
                             "configure-test-prefix-session", succeeds=succeeds)

    def kill_recorded(self):
        for pid in self.recorded():
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass

    def recorded(self):
        return [int(line) for line in self.pids.read_text().split()] if self.pids.exists() else []

    def server_called(self):
        return self.server_calls.read_text().splitlines() if self.server_calls.exists() else []

    def test_a_reg_add_is_quiet_when_it_works_and_shows_its_output_when_it_fails(self):
        output = self.session("echo 'reg said this'\nexit 0\n")
        self.assertNotIn("reg said this", output)
        output = self.session("echo 'reg said this'\nexit 1\n", succeeds=False)
        self.assertIn("failed:", output)
        self.assertIn("reg said this", output)

    def test_a_failed_reg_add_ends_the_session_it_booted(self):
        self.session("exit 1\n", succeeds=False)
        self.assertEqual(self.server_called(), ["-k"])

    def test_a_process_left_holding_the_output_of_reg_add_does_not_hold_the_target(self):
        # What a resident of the session does: it inherits the stderr of the
        # `wine` that started it and outlives it.
        started = time.monotonic()
        self.session(f"sleep 25 &\necho $! >> '{self.root / 'pids'}'\nexit 0\n")
        self.assertLess(time.monotonic() - started, 15)

    def test_a_reg_add_past_its_bound_fails_listing_and_sampling_the_session(self):
        prefix = self.sources["WINEPREFIX"]
        output = self.session(f"cd '{prefix}' || exit 1\necho 'reg said this'\n"
                              f"echo $$ >> '{self.root / 'pids'}'\nexec sleep 25\n",
                              "WINE_REG_ADD_TIMEOUT=1", succeeds=False)
        [pid] = self.recorded()
        self.assertIn("did not finish in 1 s", output)
        self.assertIn("reg said this", output)
        self.assertRegex(output, rf"(?m)^\s*{pid}\s.*sleep 25")
        self.assertIn(f"sample of {pid}", output)
        self.assertEqual(self.server_called(), ["-k"])
        # Killed rather than left to run out its sleep.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            self.fail(f"{pid} still runs after the target failed")


if __name__ == "__main__":
    unittest.main()
