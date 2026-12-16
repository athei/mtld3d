#!/usr/bin/env python3
"""Check executable discovery and benchmark launch settings at their Makefile consumers."""

import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile
import unittest


MAKEFILE = Path(__file__).resolve().parent.parent / "Makefile"
PE_TARGETS = {
    "i686": "i686-pc-windows-msvc",
    "x86_64": "x86_64-pc-windows-msvc",
    "aarch64": "aarch64-pc-windows-msvc",
}
# The legs of `make test` that share WINE_SDK, each named after its test
# binaries, with the build it installs and the PE target of those binaries:
# the x86_64 leg runs the x86_64 binaries against the ARM64X build.
LEGS = {"i686": ("i686", PE_TARGETS["i686"]), "x86_64": ("arm64x", PE_TARGETS["x86_64"])}
# The variables of the two-Wine layout, which the Makefile refuses; a shell
# that still exports one would stop every run here.
OLD_VARIABLES = ("WINE_X86_64", "WINE_ARM64", "WINE_SDK_ARM64X", "EC", "ARM64")


class E2eDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mtld3d-e2e-discovery-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        # Every install leaf is left out, so the Wine is never read beyond the
        # compatdb.so of Mach9 v0.8.0, whose key the Wine goals check for
        # while the Makefile parses.
        self.wine_sdk = self.root / "wine-arm64"
        compatdb = self.wine_sdk / "lib/wine/aarch64-unix/compatdb.so"
        compatdb.parent.mkdir(parents=True)
        compatdb.write_text("\0dpi_aware\0gcmouse\0emulate_modeset\0force_nx\0")
        self.test_exes = {
            arch: self.root / f"{target}.exe" for arch, target in PE_TARGETS.items()
        }
        for test_exe in self.test_exes.values():
            test_exe.touch()
        self.fake_build = self.root / "fake-build"
        self.fake_build.write_text(
            "#!/bin/sh\n"
            "target=$1\n"
            "previous=\n"
            "for argument in \"$@\"; do\n"
            "    if [ \"$previous\" = --target ]; then target=$argument; break; fi\n"
            "    previous=$argument\n"
            "done\n"
            f"printf '{{\"reason\":\"compiler-artifact\",\"executable\":\"%s/%s.exe\"}}\\n' "
            f"{shlex.quote(str(self.root))} \"$target\"\n"
            "[ \"$target\" != \"$FAIL_TARGET\" ] || exit 23\n"
        )
        self.fake_build.chmod(0o755)
        (self.root / "cargo").symlink_to(self.fake_build)
        # The macOS e2e binary where this toolchain puts a test binary with a
        # custom entry, and a native build that reports it beside an artifact
        # with no executable; NATIVE_EXES adds more `e2e-<hash>` lines.
        self.native_exe = self.root / "native/build/mtld3d-tests-0a1b/out/e2e-0123abcd"
        self.native_exe.parent.mkdir(parents=True)
        self.native_exe.write_text("native e2e")
        self.native_dylib = self.root / "native/libd3d9.dylib"
        self.native_dylib.write_text("native dylib")
        self.fake_native_build = self.root / "fake-native-build"
        self.fake_native_build.write_text(
            "#!/bin/sh\n"
            "printf '{\"reason\":\"compiler-artifact\",\"executable\":null}\\n'\n"
            f"for exe in {shlex.quote(str(self.native_exe))} $NATIVE_EXES; do\n"
            "    printf '{\"reason\":\"compiler-artifact\",\"executable\":\"%s\"}\\n' \"$exe\"\n"
            "done\n"
            "[ \"$FAIL_TARGET\" != native ] || exit 23\n"
        )
        self.fake_native_build.chmod(0o755)
        self.environment = os.environ.copy()
        for name in ("MAKEFLAGS", "MFLAGS", "GNUMAKEFLAGS", "MAKEOVERRIDES", "MAKELEVEL",
                     "ISOLATED", "STAGE", "WINE_INSTALL_DIR", *OLD_VARIABLES):
            self.environment.pop(name, None)
        self.environment["PATH"] = f"{self.root}{os.pathsep}{self.environment['PATH']}"

    def run_make(self, *arguments, fail_target, native_exes=""):
        environment = self.environment.copy()
        environment["FAIL_TARGET"] = fail_target
        environment["NATIVE_EXES"] = native_exes
        result = subprocess.run(
            [
                "make",
                "--no-print-directory",
                "-f",
                str(MAKEFILE),
                f"WINE_SDK={self.wine_sdk}",
                f"ISOLATED_ROOT={self.root / '.wine-isolated'}",
                "ISOLATED_REGISTRY=",
                "BUILD_ID=e2e-discovery-test",
                f"E2E_EXES_BUILD={self.fake_build} $(1)",
                f"NATIVE_E2E_EXE_BUILD={self.fake_native_build}",
                f"NATIVE_D3D_DYLIB={self.native_dylib}",
                "DSYMUTIL=true",
                "-o",
                "native-d3d",
                *arguments,
            ],
            cwd=MAKEFILE.parent,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
        )
        return result

    def assert_discovery_failed(self, result):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("Error 23", result.stdout)

    def test_partial_output_does_not_reach_either_runner(self):
        for leg, (build, target) in LEGS.items():
            with self.subTest(leg=leg):
                runner_marker = self.root / f"runner-{leg}-ran"
                runner = self.root / f"runner-{leg}"
                runner.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(runner_marker))}\n")
                runner.chmod(0o755)
                result = self.run_make(
                    "-o",
                    f"install-windows-{build}",
                    "-o",
                    "install-unix-arm64",
                    "MAKE=true",
                    f"E2E_RUNNER={runner}",
                    "E2E_RUNNER_DIR=.",
                    f"test-e2e-{leg}",
                    fail_target=target,
                )
                self.assertFalse(runner_marker.exists(), result.stdout)
                self.assert_discovery_failed(result)

    def test_benchmark_logging_does_not_inherit_shell_filters(self):
        suite = self.root / "e2e-fixture.exe"
        suite.touch()
        log_dir = self.root / "bench-logs"
        marker = self.root / "bench-environment"
        runner = self.root / "bench-runner"
        runner.write_text(
            "#!/bin/sh\n"
            f"printf '%s\\n' \"$RUST_LOG\" > {shlex.quote(str(marker))}\n"
            f"touch {shlex.quote(str(log_dir / 'bench-fixture.txt'))}\n"
        )
        runner.chmod(0o755)
        for pe in ["warn", "off"]:
            with self.subTest(pe=pe):
                self.environment["RUST_LOG"] = pe
                marker.unlink(missing_ok=True)
                result = self.run_make(
                    "-o",
                    "install-windows-i686",
                    "-o",
                    "install-unix-arm64",
                    "MAKE=true",
                    f"E2E_RUNNER={runner}",
                    "E2E_RUNNER_DIR=.",
                    f"BENCH_EXES={suite}",
                    f"LOG_DIR={log_dir}",
                    "bench",
                    fail_target="",
                )
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertEqual(marker.read_text(), "info\n")

    def test_the_native_leg_runs_the_one_e2e_binary_cargo_reports_beside_the_dylib(self):
        runner = self.root / "native-runner"
        runner.write_text("#!/bin/sh\nfor last; do :; done\n"
                          "printf 'runner:%s\\n' \"$*\"\n"
                          "ls \"$(dirname \"$last\")\" | sed 's/^/beside:/'\n")
        runner.chmod(0o755)
        leg = self.root / "native-leg"
        # A binary an earlier build left in the leg directory: the run must
        # not hand it to the runner beside the fresh one.
        leg.mkdir()
        (leg / "e2e-deadbeef").write_text("stale")
        arguments = (f"E2E_RUNNER={runner}", "E2E_RUNNER_DIR=.", f"NATIVE_E2E_DIR={leg}",
                     "test-e2e-native-d3d")
        result = self.run_make(*arguments, fail_target="")
        self.assertEqual(result.returncode, 0, result.stdout)
        runs = [line for line in result.stdout.splitlines() if line.startswith("runner:")]
        self.assertEqual(len(runs), 1, result.stdout)
        self.assertTrue(runs[0].endswith(f" -- {leg}/e2e-0123abcd"), runs[0])
        self.assertNotIn("e2e-deadbeef", runs[0])
        beside = sorted(line[len("beside:"):] for line in result.stdout.splitlines()
                        if line.startswith("beside:"))
        self.assertEqual(beside, ["e2e-0123abcd", "libd3d9.dylib"], result.stdout)
        self.assertEqual((leg / "libd3d9.dylib").read_text(), "native dylib")
        # Two `e2e-<hash>` executables, or a failed build, run nothing.
        other = self.native_exe.parent / "e2e-4567cdef"
        other.write_text("another")
        for native_exes, fail_target in ((str(other), ""), ("", "native")):
            with self.subTest(native_exes=native_exes, fail_target=fail_target):
                result = self.run_make(*arguments, fail_target=fail_target,
                                       native_exes=native_exes)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertFalse(any(line.startswith("runner:")
                                     for line in result.stdout.splitlines()), result.stdout)
        self.assertIn("named no single e2e-<hash> executable",
                      self.run_make(*arguments, fail_target="", native_exes=str(other)).stdout)

    def test_partial_output_is_not_staged(self):
        # The test binaries `stage-tests` takes, in its order: the i686 ones,
        # the x86_64 ones run by the x86_64 legs, the aarch64 ones the
        # native ARM64 leg runs, then the macOS one with the native dylib
        # beside it. A run with no failure stages all four.
        order = ["i686", "x86_64", "aarch64", "native"]
        cases = [*PE_TARGETS.items(), ("native", "native"), ("none", "")]
        for failed_arch, failed_target in cases:
            with self.subTest(failed_arch=failed_arch):
                stage_dir = self.root / f"stage-{failed_arch}"
                stage_tar = self.root / f"stage-tests-{failed_arch}.tar"
                complete_tar = self.root / f"stage-{failed_arch}.tar"
                # What `stage-build` put there, which this half leaves alone.
                built = stage_dir / "aarch64-windows/d3d9.dll"
                built.parent.mkdir(parents=True)
                built.write_text("stage-build")
                # An earlier run's tars: this half's own and the complete one,
                # both stale once the half starts.
                stage_tar.write_text("stale")
                complete_tar.write_text("stale")
                result = self.run_make(
                    "WINE_SDK_REQUIRE=",
                    "LLVM_MINGW_REQUIRE=",
                    "ARM64X_REQUIRE_TARGETS=",
                    f"STAGE_DIR={stage_dir}",
                    f"STAGE_TESTS_OUT={stage_tar}",
                    f"STAGE_OUT={complete_tar}",
                    "stage-tests",
                    fail_target=failed_target,
                )
                for arch, test_exe in self.test_exes.items():
                    staged = stage_dir / f"tests/{arch}" / test_exe.name
                    # Only the binaries of the arches staged before the one that failed.
                    before = failed_arch == "none" or order.index(arch) < order.index(failed_arch)
                    self.assertEqual(staged.exists(), before, result.stdout)
                # The native half only when every build succeeded: binary and dylib, or neither.
                native = stage_dir / "native-d3d"
                self.assertEqual((native / self.native_exe.name).exists(), failed_arch == "none",
                                 result.stdout)
                self.assertEqual((native / "libd3d9.dylib").exists(), failed_arch == "none",
                                 result.stdout)
                self.assertEqual(built.read_text(), "stage-build", result.stdout)
                self.assertTrue((stage_dir / "tests/aarch64").is_dir(), result.stdout)
                self.assertFalse((stage_dir / "x86_64-windows").exists(), result.stdout)
                self.assertFalse(complete_tar.exists(), result.stdout)
                if failed_arch == "none":
                    self.assertEqual(result.returncode, 0, result.stdout)
                    with tarfile.open(stage_tar) as packed:
                        tops = {name.split("/", 1)[0] for name in packed.getnames()}
                    self.assertEqual(tops, {"tests", "native-d3d"}, result.stdout)
                else:
                    self.assertFalse(stage_tar.exists(), result.stdout)
                    self.assert_discovery_failed(result)


if __name__ == "__main__":
    unittest.main()
