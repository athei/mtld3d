#!/usr/bin/env python3
"""Test scripts/clock-measure.py: its analyzer on generated traces, its runs against stand-ins.

The runs go through the driver in this process, with a stand-in `wine`
that copies a prepared run into the directory `log.dir` names and stand-in
`wineserver`, `osascript`, `lsappinfo`, `pgrep`, `ps` and `caffeinate`
first on PATH, and the display's mode read from a file instead of
CoreGraphics, so nothing reaches Wine, the window server or the display,
and no process of the machine's own changes the outcome. The driver's
waits are shortened to keep a run near a second.
"""

import argparse
import contextlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parent / "clock-measure.py"
SPEC = importlib.util.spec_from_file_location("clock_measure", SCRIPT)
clock = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(clock)


def outcome_steady(seq):
    """The outcome of a 120 Hz run with some frames dropped, some unpresented and some never shown."""
    if seq % 100 == 0:
        return "drop-overtaken"
    if seq % 150 == 7:
        return "shown-unpresented"
    if seq % 170 == 3:
        return "released-only"
    return "shown"


def write_run(d, case="full_120hz", rate=120.0, display=120.0, warm=12, measured=600,
              build=("v-base", "IMG-B"), latency_us=30_000, outcome=lambda seq: "shown",
              meta_case=None, logs=1, mode=0, attach_display=None, layer_lines=(), change=None,
              restore_display=None):
    """Write the files one probe run leaves: the layer's log, `meta.txt` and `returns-us.txt`.

    Ticks fall on the clock's period and each shown frame reaches the
    screen `latency_us` later, on the display's next refresh when the two
    rates differ. `mode` is the rate the case's `Reset` asked for. With
    `attach_display` the window attaches on a display at that rate, which
    then changes to `display`; `layer_lines` go in after the attach. A
    `change` of `(seq, hz)` switches the display to `hz` before frame
    `seq`. With `restore_display` the device release after the last frame
    restores the display to that rate, as a real mode set's run ends.
    """
    d.mkdir(parents=True, exist_ok=True)
    period = 1e6 / rate
    refresh = 1e6 / display if display else period
    lines = [f"[T INFO  mtld3d::unix] mtld3d.so {build[0]} {build[1]} initialized as aarch64",
             f"[T INFO  mtld3d::unix] present: window 0x1 clocked at {rate:g} Hz "
             f"(display at {attach_display or display:g} Hz)"]
    if attach_display:
        lines.append(f"[T INFO  mtld3d::unix] present: 'Built-in Retina Display' display at {display:.5f} Hz "
                     f"(was {attach_display:.5f} Hz)")
    lines.extend(layer_lines)
    previous = None
    for seq in range(1, warm + measured + 1):
        tick = 1_000_000 + round(seq * period)
        kind = outcome(seq)
        if change and change[0] == seq:
            lines.append(f"[T INFO  mtld3d::unix] present: 'Built-in Retina Display' display at "
                         f"{change[1]:.5f} Hz (was {display:.5f} Hz)")
        lines.append(f"[T TRACE mtld3d::unix::present] clock: seq={seq} tick_us={tick} late_us=10 released "
                     "ahead_us=60000")
        if kind == "released-only":
            continue
        shown = "shown" if kind.startswith("shown") else kind
        lines.append(f"[T TRACE mtld3d::unix::present] clock: seq={seq} tick_us={tick} late_us=10 {shown}")
        if kind != "shown":
            continue
        t = tick + latency_us
        if display and display != rate:
            t = round(math.ceil(t / refresh - 1e-9) * refresh)
        interval = t - previous if previous else round(refresh)
        previous = t
        lines.append(f"[T TRACE mtld3d::unix::present] presented: seq={seq} interval_us={interval} "
                     f"wait_us=0 t_us={t}")
    if restore_display:
        lines.append(f"[T INFO  mtld3d::unix] present: 'Built-in Retina Display' display at "
                     f"{restore_display:.5f} Hz (was {display:.5f} Hz)")
        lines.append(f"[T INFO  mtld3d::d3d9::display] fullscreen left (device release) on window 0x1: "
                     f"registry display mode 3456x2234@{restore_display:g}Hz restored "
                     f"(was 3456x2234@{display:g}Hz); window 640x480 at (64, 64)")
    for n in range(logs):
        (d / f"clock_measure-{n}.log").write_text("\n".join(lines) + "\n")
    (d / "meta.txt").write_text(
        f"case {meta_case or case} entries 'present.clock={rate:g}' mode Some({mode}) interval 0x1 640x480 "
        f"foreground true warm {warm} measured {measured} layers 0\n")
    (d / "returns-us.txt").write_text("".join(f"{k * period:.1f}\n" for k in range(measured + 1)))


class AnalyzerTests(unittest.TestCase):
    """The numbers `analyze` reads from a trace, and the traces it refuses."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="clock-measure-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_every_outcome_but_shown_counts_as_not_shown(self):
        write_run(self.root / "run", outcome=outcome_steady)
        r = clock.analyze(self.root / "run")
        lost = r["not_shown_per_min"]
        self.assertNotIn("shown", lost)
        self.assertAlmostEqual(lost["drop-overtaken"], 72.0, places=3)
        self.assertAlmostEqual(lost["shown-unpresented"], 48.0, places=3)
        self.assertAlmostEqual(lost["released-only"], 36.0, places=3)
        self.assertEqual(r["t2s"], (30.0, 30.0, 30.0))
        self.assertAlmostEqual(r["empty_per_min"], 156.0, places=3)
        self.assertAlmostEqual(r["offpattern_per_min"], 156.0, places=3)
        self.assertEqual((r["stamp"], r["image"]), ("v-base", "IMG-B"))

    def test_a_clock_below_the_display_counts_no_empty_refreshes(self):
        write_run(self.root / "run", rate=50.0, display=60.0, measured=300)
        r = clock.analyze(self.root / "run")
        self.assertIsNone(r["empty_per_min"])
        self.assertEqual(r["offpattern_per_min"], 0.0)
        self.assertEqual(r["not_shown_per_min"], {})

    def test_a_display_at_zero_hz_is_refused(self):
        write_run(self.root / "run", display=0.0)
        with self.assertRaisesRegex(clock.AnalysisError, "display at 0 Hz"):
            clock.analyze(self.root / "run")

    def test_the_rate_a_mode_set_switched_the_display_to_wins_over_the_attach(self):
        write_run(self.root / "run", rate=59.94, display=59.94006, attach_display=120.0, measured=300)
        r = clock.analyze(self.root / "run")
        self.assertEqual(r["display_hz"], 59.94006)
        self.assertEqual(r["display_rates"], [59.94006, 120.0])

    def test_the_rate_of_the_measured_frames_wins_over_the_restore_at_device_release(self):
        write_run(self.root / "run", case="full50_50hz", rate=50.0, display=50.0, attach_display=120.0,
                  restore_display=120.0, mode=50, measured=300)
        r = clock.analyze(self.root / "run")
        self.assertEqual(r["display_hz"], 50.0)
        self.assertEqual(r["window_rates"], [50.0])
        self.assertEqual(r["display_rates"], [50.0, 120.0])
        # On the 120 Hz grid a 50 Hz clock would count no empty refreshes at all.
        self.assertEqual((r["empty_per_min"], r["offpattern_per_min"]), (0.0, 0.0))
        self.assertEqual(clock.modeset_errors(self.root / "run", r), [])

    def test_a_rate_change_inside_the_measured_window_fails_a_modeset_run(self):
        # The numbers then have no one refresh grid; the rate at the first
        # measured frame still names the panel.
        write_run(self.root / "run", case="full50_50hz", rate=50.0, display=50.0, attach_display=120.0,
                  restore_display=120.0, mode=50, measured=300, change=(100, 60.0))
        r = clock.analyze(self.root / "run")
        self.assertEqual(r["display_hz"], 50.0)
        self.assertEqual(r["window_rates"], [50.0, 60.0])
        self.assertIn("changed rate inside the measured window", "\n".join(r["lines"]))
        self.assertEqual(clock.modeset_errors(self.root / "run", r),
                         ["the display changed rate inside the measured window: 50 60 Hz"])

    def test_a_rate_change_in_the_warm_up_is_the_rate_of_the_measured_frames(self):
        write_run(self.root / "run", case="full50_50hz", rate=50.0, display=50.0, attach_display=120.0,
                  mode=50, measured=300, change=(5, 48.0))
        r = clock.analyze(self.root / "run")
        self.assertEqual((r["display_hz"], r["window_rates"]), (48.0, [48.0]))
        self.assertIn("the display ran at 48 Hz when the measured frames began",
                      " ".join(clock.modeset_errors(self.root / "run", r)))

    def test_an_emulated_run_reads_its_attach_line(self):
        write_run(self.root / "run", rate=50.0, display=60.0, measured=300)
        r = clock.analyze(self.root / "run")
        self.assertEqual((r["display_hz"], r["window_rates"], r["display_rates"]), (60.0, [60.0], [60.0]))

    def test_a_requested_whole_rate_takes_a_display_rate_from_it_up_to_the_next(self):
        # Wine cuts a mode's rate to whole hertz when it lists the mode and
        # when it matches a request, so `mode Some(hz)` is met by [hz, hz + 1).
        for hz, display, passes in ((59, 60.0, False), (60, 59.94, False), (59, 59.94006, True),
                                    (60, 60.0, True), (60, 61.0, False), (59, 59.0, True),
                                    (60, 59.999, False)):
            with self.subTest(hz=hz, display=display):
                run = self.root / f"run-{hz}-{display:g}"
                run.mkdir()
                (run / "meta.txt").write_text(f"case full{hz}_{hz}hz mode Some({hz}) interval 0x1\n")
                errors = clock.modeset_errors(run, {"display_hz": display, "window_rates": [display]})
                self.assertEqual(errors == [], passes, errors)
                if not passes:
                    self.assertIn(f"asked for the {hz} Hz mode", errors[0])

    def test_a_run_with_no_display_rate_before_the_measured_frames_is_refused(self):
        write_run(self.root / "run")
        log = self.root / "run/clock_measure-0.log"
        lines = log.read_text().splitlines()
        # The attach line, the run's only `display at`, after every frame.
        attach = lines.pop(1)
        log.write_text("\n".join(lines + [attach]) + "\n")
        with self.assertRaisesRegex(clock.AnalysisError, "no `display at <N> Hz` before the first measured"):
            clock.analyze(self.root / "run")

    def test_fewer_than_three_returns_are_refused(self):
        write_run(self.root / "run")
        (self.root / "run/returns-us.txt").write_text("0.0\n8333.3\n")
        with self.assertRaisesRegex(clock.AnalysisError, "2 returns"):
            clock.analyze(self.root / "run")

    def test_each_leg_loads_one_image_and_two_legs_two(self):
        self.assertEqual(clock.check_images({"base": {"B"}, "cand": {"C"}}, False), [])
        self.assertEqual(clock.check_images({"base": {"B"}, "cand": {"B"}}, True), [])
        self.assertRegex(" ".join(clock.check_images({"base": {"B"}, "cand": {"B"}}, False)),
                         "Both legs loaded the image B")
        self.assertRegex(" ".join(clock.check_images({"base": {"B", "X"}, "cand": {"C"}}, False)),
                         "base leg's runs loaded 2 images")


class DisplayModeTests(unittest.TestCase):
    """The real CoreGraphics read, which RunTests replaces with a file."""

    def test_the_main_display_mode_is_pixels_at_a_rate(self):
        mode = clock.main_display_mode()
        if mode is None:
            self.skipTest("CoreGraphics reports no mode for the main display here (no display session)")
        self.assertRegex(mode, r"^\d+x\d+ px @ [\d.]+ Hz$")


class RunTests(unittest.TestCase):
    """What `run` starts, in which order, and which runs it fails."""

    START_MODE = "3456x2234 px @ 120 Hz"
    STUCK_MODE = "3456x2234 px @ 60 Hz"

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="clock-measure-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.tools = self.root / "tools"
        self.tools.mkdir()
        self.templates = self.root / "templates"
        self.display = self.tools / "display"
        self.display.write_text(self.START_MODE)
        for name, value in (("IDLE_INTERVAL", 0.05), ("IDLE_TIMEOUT", 5.0), ("CPU_WINDOW", 0.02),
                            ("FRONT_POLL", 0.3), ("FRONT_SETTLE", 0.1), ("DISPLAY_SETTLE", 0.3),
                            ("DISPLAY_POLL", 0.05),
                            ("main_display_mode", lambda: self.display.read_text() or None)):
            self.addCleanup(setattr, clock, name, getattr(clock, name))
            setattr(clock, name, value)
        path = os.environ["PATH"]
        self.addCleanup(os.environ.__setitem__, "PATH", path)
        os.environ["PATH"] = f"{self.tools}{os.pathsep}{path}"
        rules = os.environ.pop("WINE_COMPATDB", None)
        if rules is not None:
            self.addCleanup(os.environ.__setitem__, "WINE_COMPATDB", rules)
        self.addCleanup(os.environ.pop, "WINE_COMPATDB", None)
        # Writes compatdb's line for the rule as compatdb does unless `old-wine`
        # is there, leaves the display in another mode when `stuck` is, and in
        # one CoreGraphics does not report when `unread` is.
        self.tool("wine", f"""#!{sys.executable} -I
import os, re, shutil, sys, time
from pathlib import Path
tools = Path({str(self.tools)!r})
exe, case = sys.argv[1], sys.argv[2]
dlls = os.environ.get("WINEDLLPATH", "")
rules = os.environ.get("WINE_COMPATDB", "unset").split("\\n")
with open(tools / "calls.log", "a") as calls:
    calls.write(f"{{case}} {{dlls}}\\n")
with open(tools / "compatdb.log", "a") as log:
    log.write("|".join(rules) + "\\n")
if {clock.MODESET_RULE!r} in rules and not (tools / "old-wine").exists():
    line = len(rules) - rules[::-1].index({clock.MODESET_RULE!r})
    ignored = ": ntdll lacks set_compat_emulate_modeset, ignored" if (tools / "no-hook").exists() else ""
    print(f"compatdb:   emulate_modeset = false, WINE_COMPATDB line {{line}}{{ignored}}", file=sys.stderr)
if (tools / "stuck").exists() and case != "--list":
    (tools / "display").write_text({self.STUCK_MODE!r})
if (tools / "unread").exists() and case != "--list":
    (tools / "display").write_text("")
if case == "--list":
    print("full_120hz\\nfull_50hz\\nfull_60hz\\ntwo_logs_120hz\\nwrong_120hz\\nzero_120hz\\n"
          "crash_120hz\\ndbg_120hz\\nfull59_59_94hz\\nfull60_60hz\\npanel60_60hz\\nrefused60_60hz\\n"
          "full50_50hz\\nchange50_50hz")
    sys.exit(0)
def frontmost_calls():
    log = tools / "osascript.log"
    return log.read_text().count("frontmost") if log.exists() else 0
# The driver's front helper finds this process through front.pid, so what it
# has sampled and set counts from here on.
sampled = tools / "front-sampled"
sampled.unlink(missing_ok=True)
set_before = frontmost_calls()
shown = tools / "front-shown.pid"
shown.unlink(missing_ok=True)
if case == "full_60hz":
    shown.write_text("1")
(tools / "front.pid").write_text(str(os.getpid()))
out = Path(re.search(r"log\\.dir=Z:([^;]+)", os.environ["MTLD3D_CONFIG"]).group(1))
files = sorted((Path({str(self.templates)!r}) / f"{{case}}@{{Path(dlls).name}}").iterdir())
for f in files:
    if f.name != "meta.txt":
        shutil.copy(f, out / f.name)
# Stays up until the helper has sampled the front app once, which it logs as
# FRONT before it next checks for the stop; for full_60hz until it has also
# made the probe frontmost again after a NOT-FRONT, which it logs first. A
# fixed time loses to a loaded machine. The bound only ends a hang.
def ready():
    if case == "full_60hz":
        return frontmost_calls() >= set_before + 2
    return sampled.exists()
deadline = time.monotonic() + 60
while not ready() and time.monotonic() < deadline:
    time.sleep(0.01)
for f in files:
    if f.name == "meta.txt":
        shutil.copy(f, out / f.name)
if case == "dbg_120hz":
    (tools / "winedbg").write_text("999 0:00.00 C:\\\\windows\\\\system32\\\\winedbg.exe\\n")
if case == "crash_120hz":
    print("wine: Unhandled page fault on read access to 00000000 at address 00401000", file=sys.stderr)
    sys.exit(3)
""")
        # Says something and, when `server-fails` is there, exits 3.
        self.tool("wineserver", f"""#!/bin/sh
[ "$1" = "-k" ] && rm -f '{self.tools}/winedbg'
echo "wineserver $1 said this"
[ -f '{self.tools}/server-fails' ] && exit 3
exit 0
""")
        self.tool("pgrep", f"""#!{sys.executable} -I
import os, sys
from pathlib import Path
tools = Path({str(self.tools)!r})
pid = int((tools / "front.pid").read_text()) if (tools / "front.pid").exists() else 0
if not pid:
    sys.exit(1)
try:
    os.kill(pid, 0)
except OSError:
    sys.exit(1)
print(pid)
""")
        self.tool("lsappinfo", f"""#!{sys.executable} -I
import sys
from pathlib import Path
tools = Path({str(self.tools)!r})
pid = (tools / "front.pid").read_text().strip() if (tools / "front.pid").exists() else ""
shown = tools / "front-shown.pid"
shown = shown.read_text().strip() if shown.exists() else pid
if sys.argv[1] == "find":
    print("ASN:0x0-0x1:" if sys.argv[2] == f"pid={{pid}}" else "")
elif sys.argv[1] == "front":
    print("ASN:0x0-0x1:")
else:
    (tools / "front-sampled").touch()
    print(f'"probe" ASN:0x0-0x1:\\n    pid = {{shown}}')
""")
        self.tool("osascript", f"""#!/bin/sh
echo "$@" >> '{self.tools}/osascript.log'
[ -f '{self.tools}/deny' ] && {{ echo "Not authorized to send Apple events to System Events. (-1743)" >&2; exit 1; }}
exit 0
""")
        self.tool("ps", f"""#!{sys.executable} -I
from pathlib import Path
tools = Path({str(self.tools)!r})
busy, count, quiet, dbg = tools / "busy", tools / "ps.count", tools / "quiet", tools / "winedbg"
if quiet.exists():
    print(quiet.read_text().strip())
if dbg.exists():
    print(dbg.read_text().strip())
if busy.exists():
    n = int(count.read_text()) + 1 if count.exists() else 1
    count.write_text(str(n))
    pid, command = busy.read_text().split(None, 1)
    print(f"{{pid}} {{n}}:00:00.00 {{command.strip()}}")
""")
        self.tool("caffeinate", f"#!/bin/sh\necho \"$@\" > '{self.tools}/caffeinate.log'\nexec sleep 600\n")
        for leg, build in (("base", ("v-base", "IMG-B")), ("cand", ("v-cand", "IMG-C"))):
            for case, rate, display in (("full_120hz", 120.0, 120.0), ("full_50hz", 50.0, 60.0),
                                        ("full_60hz", 60.0, 60.0)):
                write_run(self.templates / f"{case}@{leg}", case=case, rate=rate, display=display,
                          measured=300, build=build)
            write_run(self.templates / f"two_logs_120hz@{leg}", case="two_logs_120hz", build=build, logs=2)
            write_run(self.templates / f"wrong_120hz@{leg}", case="wrong_120hz", build=build,
                      meta_case="full_120hz")
            write_run(self.templates / f"zero_120hz@{leg}", case="zero_120hz", build=build, display=0.0)
            for case in ("crash_120hz", "dbg_120hz"):
                write_run(self.templates / f"{case}@{leg}", case=case, build=build)
            # Mode sets that switched the panel from 120 Hz to the case's mode,
            # and one that left it at 120 Hz, as an emulated mode set does.
            for case, rate, display, attach in (("full59_59_94hz", 59.94, 59.94006, 120.0),
                                                ("full60_60hz", 60.0, 60.0, 120.0),
                                                ("panel60_60hz", 60.0, 120.0, None)):
                write_run(self.templates / f"{case}@{leg}", case=case, rate=rate, display=display,
                          attach_display=attach, mode=math.floor(rate), measured=300, build=build)
            # Mode sets whose device release restored the panel's 120 Hz, one
            # of them with the display switching rate between measured frames.
            for case, change in (("full50_50hz", None), ("change50_50hz", (100, 60.0))):
                write_run(self.templates / f"{case}@{leg}", case=case, rate=50.0, display=50.0,
                          attach_display=120.0, restore_display=120.0, change=change, mode=50,
                          measured=300, build=build)
            self.refused_run(leg, build, self.RATE_REFUSED)

    RATE_REFUSED = ("[T INFO  mtld3d::d3d9::display] display: the game asks for 60 Hz at 3456x2234 and user32 "
                    "lists no such rate at this size (ret=-2), so the display runs at 120 Hz; with Wine's "
                    "EmulateModeset on, Wine lists each size at 60 Hz and at the display's own rate only")
    SIZE_REFUSED = ("[T WARN  mtld3d::d3d9::display] ChangeDisplaySettingsW(3456x2234) failed (ret=-2); the "
                    "window covers the monitor instead and present scales the frame, so mouse coordinates stay "
                    "in monitor space")

    def refused_run(self, leg, build, line):
        """The `refused60_60hz` run of `leg`: the layer logs `line` and the display's rate matches the mode."""
        write_run(self.templates / f"refused60_60hz@{leg}", case="refused60_60hz", rate=60.0, display=60.0,
                  attach_display=120.0, mode=60, measured=300, build=build, layer_lines=(line,))

    def tool(self, name, text):
        path = self.tools / name
        path.write_text(text)
        path.chmod(0o755)

    def run_batch(self, cases, *legs, allow_same_image=False, modeset=False):
        """Run the driver's `run` on the stand-ins; its exit status, and the batch directory."""
        out = self.root / "batch"
        args = argparse.Namespace(
            out=str(out), wine=str(self.tools / "wine"), prefix=str(self.root / "prefix"),
            exe=str(self.root / "bin/clock_measure.exe"), cases=cases, rounds=1, config="a=b",
            log_filter="trace", leg=[list(leg) for leg in legs], allow_same_image=allow_same_image,
            modeset=modeset)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as done:
            clock.command_run(args)
        return done.exception.code, out

    def statuses(self, out):
        return sorted((json.loads(p.read_text()) for p in (out / "runs").glob("*/run.json")),
                      key=lambda s: s["index"])

    def calls(self):
        return (self.tools / "calls.log").read_text().splitlines()

    def test_the_legs_alternate_and_list_runs_with_the_first_legs_layer(self):
        code, out = self.run_batch("full_120hz full_50hz", ("base", "v-base", "/x/base"),
                                   ("cand", "v-cand", "/x/cand"))
        self.assertEqual(self.calls(), ["--list /x/base", "full_120hz /x/base", "full_120hz /x/cand",
                                        "full_50hz /x/cand", "full_50hz /x/base"])
        self.assertEqual([s["errors"] for s in self.statuses(out)], [[], [], [], []])
        self.assertEqual(code, 0)
        self.assertIn("count processes", (self.tools / "osascript.log").read_text())
        self.assertIn("-d", (self.tools / "caffeinate.log").read_text())
        report = (out / "report.md").read_text()
        self.assertIn("| full_50hz | cand | 3 | 60 |", report)

    def test_a_run_of_another_case_two_logs_no_rate_or_lost_focus_fails(self):
        code, out = self.run_batch("two_logs_120hz wrong_120hz zero_120hz full_60hz",
                                   ("this", "v-base", "/x/base"))
        self.assertEqual(code, 1)
        errors = [" ".join(s["errors"]) for s in self.statuses(out)]
        self.assertIn("2 layer logs", errors[0])
        self.assertIn("meta.txt names full_120hz, not wrong_120hz", errors[1])
        self.assertIn("display at 0 Hz", errors[2])
        self.assertGreater(self.statuses(out)[3]["front_lost"], 0)
        self.assertIn("not frontmost", errors[3])

    def test_a_crash_in_the_output_fails_the_run_and_stops_the_batch(self):
        code, out = self.run_batch("crash_120hz full_120hz", ("this", "v-base", "/x/base"))
        self.assertEqual(code, 1)
        statuses = self.statuses(out)
        self.assertEqual(len(statuses), 1)
        self.assertIn("crashed: wine: Unhandled page fault", " ".join(statuses[0]["errors"]))

    def test_a_winedbg_the_session_end_would_kill_fails_the_run_and_stops_the_batch(self):
        code, out = self.run_batch("dbg_120hz full_120hz", ("this", "v-base", "/x/base"))
        self.assertEqual(code, 1)
        statuses = self.statuses(out)
        self.assertEqual(len(statuses), 1)
        self.assertEqual(statuses[0]["winedbg"], ["999 C:\\windows\\system32\\winedbg.exe"])
        self.assertFalse((self.tools / "winedbg").exists())

    def test_winedbg_is_matched_by_its_process_name_not_by_its_arguments(self):
        # A shell watching for winedbg holds the word in its arguments only;
        # a path that merely contains it names another program.
        (self.tools / "quiet").write_text(
            "4250 0:00.00 /bin/zsh\n4251 0:00.00 /Users/me/watch-winedbg\n"
            "4252 0:00.00 C:\\windows\\system32\\winedbg.exe\n4253 0:00.00 /opt/winedbg/bin/sh\n"
            "4254 0:00.00 /opt/wine/bin/winedbg\n")
        self.assertEqual(clock.winedbg_processes(),
                         ["4252 C:\\windows\\system32\\winedbg.exe", "4254 /opt/wine/bin/winedbg"])

    def test_what_ending_each_session_said_is_kept(self):
        (self.tools / "server-fails").touch()
        code, out = self.run_batch("full_120hz", ("this", "v-base", "/x/base"))
        self.assertEqual(code, 0, [s["errors"] for s in self.statuses(out)])
        for record in (out / "wineserver.txt", *(out / "runs").glob("*/wineserver.txt")):
            text = record.read_text()
            self.assertRegex(text, r"(?m) wineserver -k: exit 3\nwineserver -k said this\n")
            self.assertRegex(text, r"(?m) wineserver -w: exit 3\nwineserver -w said this\n")
        self.assertEqual(len(list((out / "runs").glob("*/wineserver.txt"))), 1)

    def test_another_build_fails_the_run(self):
        code, out = self.run_batch("full_120hz", ("this", "v-other", "/x/base"))
        self.assertEqual(code, 1)
        self.assertIn("loaded v-base, the this leg is v-other", " ".join(self.statuses(out)[0]["errors"]))

    def test_two_legs_of_one_image_fail_unless_the_run_is_an_a_a_run(self):
        (self.templates / "full_120hz@twin").symlink_to(self.templates / "full_120hz@base")
        legs = (("base", "v-base", "/x/base"), ("cand", "v-base", "/x/twin"))
        code, out = self.run_batch("full_120hz", *legs)
        self.assertEqual(code, 1)
        self.assertIn("Both legs loaded the image IMG-B", (out / "report.md").read_text())
        code, _ = self.run_batch("full_120hz", *legs, allow_same_image=True)
        self.assertEqual(code, 0)

    def test_a_busy_machine_stops_the_batch(self):
        (self.tools / "busy").write_text("4242 /usr/bin/yes\n")
        clock.IDLE_TIMEOUT = 0.2
        code, out = self.run_batch("full_120hz full_50hz", ("this", "v-base", "/x/base"))
        self.assertEqual(code, 1)
        statuses = self.statuses(out)
        self.assertEqual(len(statuses), 1)
        self.assertIn("not idle within", statuses[0]["errors"][0])
        self.assertIn("/usr/bin/yes", statuses[0]["errors"][0])
        self.assertEqual(self.calls(), ["--list /x/base"])

    def test_busy_means_cpu_used_over_the_window_not_cpu_used_before(self):
        (self.tools / "quiet").write_text("4243 1-02:03:04.50 /usr/bin/old\n")
        self.assertEqual(clock.busy_processes(), [])
        (self.tools / "busy").write_text("4242 /usr/bin/yes\n")
        self.assertEqual([(command, pid) for _, command, pid in clock.busy_processes()],
                         [("/usr/bin/yes", 4242)])
        self.assertEqual(clock.cpu_seconds("1-02:03:04.50"), 93_784.5)

    def compatdb_rules(self):
        return (self.tools / "compatdb.log").read_text().splitlines()

    def test_modeset_adds_the_rule_after_the_callers_and_holds_the_run_to_compatdbs_line(self):
        os.environ["WINE_COMPATDB"] = "exe=*;d3d8=mtld3d"
        code, out = self.run_batch("full_120hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertEqual(code, 0, [s["errors"] for s in self.statuses(out)])
        self.assertEqual(self.compatdb_rules(), ["exe=*;d3d8=mtld3d|exe=*;emulate_modeset=false"] * 2)
        report = (out / "report.md").read_text()
        self.assertIn("- mode-sets: real, `exe=*;emulate_modeset=false`", report)
        self.assertIn(f"- display at the start: {self.START_MODE}", report)
        self.assertTrue(json.loads((out / "plan.json").read_text())["modeset"])

    def test_modeset_with_no_rules_of_the_callers_sets_the_rule_alone(self):
        code, _ = self.run_batch("full_120hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertEqual(code, 0)
        self.assertEqual(self.compatdb_rules(), ["exe=*;emulate_modeset=false"] * 2)

    def test_without_modeset_the_rules_are_the_callers(self):
        os.environ["WINE_COMPATDB"] = "exe=*;d3d8=mtld3d"
        code, out = self.run_batch("full_120hz", ("this", "v-base", "/x/base"))
        self.assertEqual(code, 0)
        self.assertEqual(self.compatdb_rules(), ["exe=*;d3d8=mtld3d"] * 2)
        self.assertIn("- mode-sets: emulated", (out / "report.md").read_text())

    def test_a_wine_whose_compatdb_does_not_apply_the_rule_fails_the_run(self):
        (self.tools / "old-wine").touch()
        code, out = self.run_batch("full_120hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertEqual(code, 1)
        self.assertIn("compatdb did not report emulate_modeset = false",
                      " ".join(self.statuses(out)[0]["errors"]))

    def test_a_rule_compatdb_ignored_fails_the_run(self):
        # compatdb names the rule and then says its ntdll had no hook for it.
        (self.tools / "no-hook").touch()
        code, out = self.run_batch("full_120hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertEqual(code, 1)
        [wine] = (out / "runs").glob("*/wine.txt")
        self.assertIn("ntdll lacks set_compat_emulate_modeset", wine.read_text())
        self.assertIn("compatdb did not report emulate_modeset = false",
                      " ".join(self.statuses(out)[0]["errors"]))

    def test_modeset_without_a_readable_display_mode_runs_nothing(self):
        clock.main_display_mode = lambda: None
        code, _ = self.run_batch("full_120hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertIn("CoreGraphics does not report the main display's mode", str(code))
        self.assertFalse((self.tools / "calls.log").exists())
        code, _ = self.run_batch("full_120hz", ("this", "v-base", "/x/base"))
        self.assertEqual(code, 0)

    def test_a_display_left_in_another_mode_fails_the_run_and_stops_the_batch(self):
        (self.tools / "stuck").touch()
        code, out = self.run_batch("full_120hz full_50hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertEqual(code, 1)
        statuses = self.statuses(out)
        self.assertEqual(len(statuses), 1)
        self.assertEqual(statuses[0]["display_left"], self.STUCK_MODE)
        self.assertIn(f"the display stayed at {self.STUCK_MODE} after the run, not {self.START_MODE}",
                      " ".join(statuses[0]["errors"]))

    def test_a_display_mode_unread_after_a_modeset_run_fails_it_and_stops_the_batch(self):
        (self.tools / "unread").touch()
        code, out = self.run_batch("full_120hz full_50hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertEqual(code, 1)
        statuses = self.statuses(out)
        self.assertEqual(len(statuses), 1)
        self.assertEqual(statuses[0]["display_left"], clock.UNREAD_DISPLAY)
        self.assertIn(f"the display stayed at {clock.UNREAD_DISPLAY} after the run",
                      " ".join(statuses[0]["errors"]))

    def test_a_display_mode_unread_after_an_emulated_run_counts_as_back(self):
        (self.tools / "unread").touch()
        code, out = self.run_batch("full_120hz full_50hz", ("this", "v-base", "/x/base"))
        self.assertEqual(code, 0, [s["errors"] for s in self.statuses(out)])
        self.assertEqual([s["display_left"] for s in self.statuses(out)], [None, None])

    def test_a_modeset_run_whose_display_switched_to_the_asked_mode_passes(self):
        code, out = self.run_batch("full59_59_94hz full60_60hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertEqual(code, 0, [s["errors"] for s in self.statuses(out)])
        report = (out / "report.md").read_text()
        self.assertIn("| full59_59_94hz | this | 1 | 59.9401 |", report)
        self.assertIn("| full60_60hz | this | 2 | 60 |", report)

    def test_a_modeset_run_left_on_the_panels_rate_fails(self):
        code, out = self.run_batch("panel60_60hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertEqual(code, 1)
        self.assertIn("the case asked for the 60 Hz mode and the display ran at 120 Hz when the measured "
                      "frames began", " ".join(self.statuses(out)[0]["errors"]))

    def test_a_modeset_run_restored_at_device_release_shows_the_rate_it_measured(self):
        code, out = self.run_batch("full50_50hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertEqual(code, 0, [s["errors"] for s in self.statuses(out)])
        self.assertIn("| full50_50hz | this | 1 | 50 |", (out / "report.md").read_text())

    def test_a_modeset_run_whose_display_changed_rate_while_measured_fails(self):
        code, out = self.run_batch("change50_50hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertEqual(code, 1)
        self.assertEqual(self.statuses(out)[0]["errors"],
                         ["the display changed rate inside the measured window: 50 60 Hz"])
        self.assertIn("| change50_50hz | this | 1 | 50 |", (out / "report.md").read_text())

    def test_the_report_reads_the_mode_errors_from_the_logs_again(self):
        # A run.json written by an analyzer that took the log's last rate.
        code, out = self.run_batch("full50_50hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertEqual(code, 0)
        [path] = (out / "runs").glob("*/run.json")
        status = json.loads(path.read_text())
        stale = "the case asked for the 50 Hz mode and the layer's last `display at` line names 120 Hz"
        status["errors"] = [stale, "exit 1"]
        path.write_text(json.dumps(status))
        with contextlib.redirect_stdout(io.StringIO()):
            failed = clock.command_report(argparse.Namespace(dir=str(out)))
        self.assertEqual(failed, 1)
        report = (out / "report.md").read_text()
        self.assertNotIn(stale, report)
        self.assertIn("| full50_50hz | this | 1 | 50 |", report)
        self.assertIn("| exit 1 |", report)

    def test_the_report_fails_a_modeset_run_it_cannot_analyze_after_dropping_its_mode_errors(self):
        code, out = self.run_batch("full50_50hz", ("this", "v-base", "/x/base"), modeset=True)
        self.assertEqual(code, 0)
        [path] = (out / "runs").glob("*/run.json")
        status = json.loads(path.read_text())
        status["errors"] = ["the case asked for the 50 Hz mode and the layer's last `display at` line "
                            "names 120 Hz"]
        path.write_text(json.dumps(status))
        (path.parent / "meta.txt").unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            failed = clock.command_report(argparse.Namespace(dir=str(out)))
        self.assertEqual(failed, 1)
        report = (out / "report.md").read_text()
        self.assertNotIn("the case asked for", report)
        self.assertIn("meta.txt is missing; the probe did not finish", report)

    def test_an_emulated_run_is_not_held_to_the_asked_mode(self):
        code, out = self.run_batch("panel60_60hz", ("this", "v-base", "/x/base"))
        self.assertEqual(code, 0, [s["errors"] for s in self.statuses(out)])

    def test_a_modeset_run_whose_layer_logged_a_refused_mode_set_fails(self):
        for line, says in ((self.RATE_REFUSED, "user32 lists no such rate at this size"),
                           (self.SIZE_REFUSED, "ChangeDisplaySettingsW(3456x2234) failed")):
            with self.subTest(says=says):
                self.refused_run("base", ("v-base", "IMG-B"), line)
                code, out = self.run_batch("refused60_60hz", ("this", "v-base", "/x/base"), modeset=True)
                self.assertEqual(code, 1)
                [errors] = [" ".join(s["errors"]) for s in self.statuses(out)]
                self.assertIn("the mode set did not take: ", errors)
                self.assertIn(says, errors)
                self.assertNotIn("the case asked for", errors)

    def test_without_automation_permission_nothing_runs(self):
        (self.tools / "deny").touch()
        code, _ = self.run_batch("full_120hz", ("this", "v-base", "/x/base"))
        self.assertIn("Automation", str(code))
        self.assertFalse((self.tools / "calls.log").exists())


if __name__ == "__main__":
    unittest.main()
