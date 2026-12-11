#!/usr/bin/env python3
"""Run the present-clock probe and read its runs: `make clock-measure` and `make clock-measure-ab`.

`run` runs the probe (`windows/tests/examples/clock_measure.rs`) once per
case and leg into a batch directory, the legs alternating which goes first
from case to case (ABBA), and ends with `report`. `report` prints the
per-case table of a batch directory and writes it to `report.md` there.
`analyze` prints the full summary of run directories. `front` keeps a Wine
process frontmost, which `run` does for every run on a thread of its own.

Every number comes from three sources: the layer's log at
`mtld3d::unix::present=trace` (`clock: seq= tick_us= late_us= <outcome>`
per clocked frame, `presented: seq= interval_us= wait_us= t_us=` per frame
the display showed, and `display at <N> Hz` for the panel's rate), and the
probe's `meta.txt` and `returns-us.txt`. docs/BUILDING.md says how to read
the table.
"""

import argparse
import bisect
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time


# A process above this share of one core when a run starts is reported.
BUSY_PERCENT = 25.0
# How long one run may take before it is killed: the longest case's warm-up
# and span (15 s and 180 s) and the Wine session's start, with room to spare.
RUN_TIMEOUT = 600
# How often the front helper checks which app is frontmost.
FRONT_POLL = 5.0
# A frame's screen time and the clock's tick count as back to the level before
# an event when the median of a quarter second is within this many ms of it.
RECOVERED_MS = 1.0
# How many display events a run lists, its summary and the report alike.
EVENTS_LISTED = 40

PRESENTED = re.compile(r"presented: seq=(\d+) interval_us=(\d+) wait_us=(\d+) t_us=(\d+)")
CLOCK = re.compile(r"clock: seq=(\d+) tick_us=(\d+) late_us=(-?\d+) (\S+)(.*)")
SUFFIX = re.compile(r"(\w+)=(-?\d+)")
DISPLAY = re.compile(r"display at ([\d.]+) Hz")
STAMP = re.compile(r"mtld3d\.so (\S+) \S+ initialized as")


class AnalysisError(Exception):
    """A run directory that cannot be read: a file missing, or a log without the trace."""


def pct(xs, p):
    """The `p`th percentile of `xs` by rank, the nearest sample at or above it."""
    s = sorted(xs)
    if not s:
        return float("nan")
    rank = math.ceil(p / 100 * len(s))
    return s[max(0, min(len(s) - 1, rank - 1))]


def slope(ts):
    """The least-squares slope of `ts` over its index, and its standard error."""
    n = len(ts)
    xbar = (n - 1) / 2
    ybar = sum(ts) / n
    sxx = sum((i - xbar) ** 2 for i in range(n))
    sxy = sum((i - xbar) * (t - ybar) for i, t in enumerate(ts))
    b = sxy / sxx
    a = ybar - b * xbar
    resid = [t - (a + b * i) for i, t in enumerate(ts)]
    sd = math.sqrt(sum(r * r for r in resid) / (n - 2))
    return b, sd / math.sqrt(sxx)


def find_log(d):
    """The layer's log of a run: `layer.log`, or the one `*.log` the layer wrote there."""
    named = d / "layer.log"
    if named.exists():
        return named
    logs = sorted(d.glob("*.log"))
    if len(logs) != 1:
        raise AnalysisError(f"{d}: {len(logs)} layer logs where one process writes one: "
                            f"{[p.name for p in logs]}")
    return logs[0]


def read_log(path):
    """The trace of one run: screen times, clocked frames, display rates, stamp, warnings."""
    presented, frames, rates, notes, seen = {}, {}, [], [], set()
    stamp = None
    with open(path, encoding="utf-8", errors="replace") as log:
        for line in log:
            m = PRESENTED.search(line)
            if m:
                presented[int(m.group(1))] = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
                continue
            m = CLOCK.search(line)
            if m:
                seq = int(m.group(1))
                frame = frames.setdefault(seq, {"tick": int(m.group(2)), "out": []})
                outcome = m.group(4)
                frame["out"].append(outcome)
                if outcome == "released":
                    frame["late"] = int(m.group(3))
                elif outcome == "shown":
                    for key, value in SUFFIX.findall(m.group(5)):
                        frame[key] = int(value)
                elif outcome == "defer":
                    frame["defers"] = frame.get("defers", 0) + 1
                continue
            m = DISPLAY.search(line)
            if m:
                rates.append(float(m.group(1)))
            m = STAMP.search(line)
            if m and stamp is None:
                stamp = m.group(1)
            if ("WARN" in line or "ERROR" in line or "clocked at" in line
                    or "dropped a clocked frame" in line or "left the present clock" in line):
                key = re.sub(r"\d", "", line[22:])[:80]
                if key not in seen:
                    seen.add(key)
                    notes.append(line.rstrip()[:230])
    return presented, frames, rates, stamp, notes


def analyze(d):
    """Every number of one run directory, with its summary lines under `lines`."""
    d = Path(d)
    try:
        meta = (d / "meta.txt").read_text()
        returns = (d / "returns-us.txt").read_text().split()
    except FileNotFoundError as missing:
        raise AnalysisError(f"{d}: {missing.filename} is missing; the probe did not finish") from None
    counts = re.search(r"warm (\d+) measured (\d+)", meta)
    clock = re.search(r"present\.clock=([\d.]+)", meta)
    case = re.match(r"case (\S+)", meta)
    if not (counts and clock and case):
        raise AnalysisError(f"{d}: meta.txt names no case, no present.clock or no counts")
    warm, measured = int(counts.group(1)), int(counts.group(2))
    rate = float(clock.group(1))
    presented, frames, rates, stamp, notes = read_log(find_log(d))
    if not rates:
        raise AnalysisError(f"{d}: the layer logged no `display at <N> Hz`, so no window was clocked")
    if not frames:
        raise AnalysisError(f"{d}: the layer logged no `clock:` line; "
                            "RUST_LOG needs mtld3d::unix::present=trace")
    display_hz = rates[-1]
    refresh = 1e6 / display_hz
    period = 1e6 / rate
    r = {"case": case.group(1), "dir": str(d), "rate": rate, "display_hz": display_hz,
         "display_rates": sorted(set(rates)), "stamp": stamp}
    out = [meta.strip(), f"DISPLAY {display_hz:g} Hz (the log's last `display at` line)"]
    if len(r["display_rates"]) > 1:
        out.append(f"  the log names several display rates: {r['display_rates']}")
    if stamp:
        out.append(f"  VER {stamp}")
    out.extend("  LOG " + n for n in notes[:28])

    ts = [float(x) for x in returns]
    iv = [b - a for a, b in zip(ts, ts[1:])]
    minutes = (ts[-1] - ts[0]) / 60e6
    b, se = slope(ts)
    r["present_hz"] = 1e6 / b
    r["ppm"] = (b - period) / period * 1e6
    r["minutes"] = minutes
    big = [(i, x) for i, x in enumerate(iv) if x > period * 1.5 + 2000]
    out.append(
        f"PRESENT n={len(iv)} rate={1e6 / b:.4f}Hz slope {r['ppm']:+.2f} ppm (se {se / period * 1e6:.2f}); "
        f"p50={pct(iv, 50) / 1000:.3f} p99={pct(iv, 99) / 1000:.3f} max={max(iv) / 1000:.3f} "
        f"min={min(iv) / 1000:.3f} ms; long calls {len(big)} "
        + " ".join(f"[{ts[i] / 1e6:.2f}s i={i} {x / 1000:.1f}ms]" for i, x in big[:6]))

    seqs = sorted(frames)
    win = seqs[warm:warm + measured]
    if not win:
        raise AnalysisError(f"{d}: {len(seqs)} clocked frames, none after the {warm} of the warm-up")
    lo, hi = win[0], win[-1]
    outcomes = {}
    for s in win:
        o = [x for x in frames[s]["out"] if x != "defer"]
        if "shown" in o:
            k = "shown" if s in presented else "shown-unpresented"
        else:
            drops = [x for x in o if x.startswith("drop")]
            k = drops[0] if drops else "released-only"
        outcomes[k] = outcomes.get(k, 0) + 1
    r["outcomes_per_min"] = {k: v / minutes for k, v in sorted(outcomes.items())}
    r["drops_per_min"] = {k: v for k, v in r["outcomes_per_min"].items() if k.startswith("drop")}
    out.append(f"FRAMES {len(win)} OUTCOMES/min " + " ".join(
        f"{k}={v:.1f}" for k, v in r["outcomes_per_min"].items()))
    out.append(f"EXPECTED drops/min={(rate - display_hz) * 60 if rate > display_hz else 0.0:.1f}")
    late = [frames[s]["late"] for s in win if "late" in frames[s]]
    if late:
        out.append(f"LATE p50={pct(late, 50)} p99={pct(late, 99)} max={max(late)} us")
    for key, name in (("lead_us", "LEAD"), ("wait_us", "WAIT"), ("target_us", "TARGET(show-tick)")):
        values = [frames[s][key] for s in win if key in frames[s]]
        if values:
            out.append(f"{name} p1={pct(values, 1) / 1000:.2f} p50={pct(values, 50) / 1000:.2f} "
                       f"p99={pct(values, 99) / 1000:.2f} max={max(values) / 1000:.2f} ms")
    deferred = [frames[s].get("defers", 0) for s in win]
    out.append(f"DEFER frames/min={sum(1 for x in deferred if x) / minutes:.1f} "
               f"calls/min={sum(deferred) / minutes:.1f}")

    pin = [(s,) + presented[s] for s in sorted(presented) if lo <= s <= hi]
    piv = [p[1] for p in pin[1:]]
    out.append(f"SEQ {lo}..{hi} presented {len(pin)} ({len(pin) / minutes:.1f}/min) minutes {minutes:.3f}")
    order = [p[3] for p in pin]
    out.append(f"ORDER presented t_us decreasing with seq: "
               f"{sum(1 for a, c in zip(order, order[1:]) if c < a)}")
    r["empty_per_min"] = r["offpattern_per_min"] = None
    if piv:
        grid(r, out, pin, piv, frames, presented, rate, display_hz, minutes)

    diffs = [presented[s][2] - frames[s]["tick"] for s in win
             if s in presented and "shown" in frames[s]["out"]]
    r["t2s"] = None
    if diffs:
        r["t2s"] = (pct(diffs, 50) / 1000, pct(diffs, 99) / 1000, max(diffs) / 1000)
        out.append(
            f"TICK-TO-SCREEN n={len(diffs)} p50={pct(diffs, 50) / 1000:.2f}ms ({pct(diffs, 50) / refresh:.2f} refr) "
            f"p99={pct(diffs, 99) / 1000:.2f}ms ({pct(diffs, 99) / refresh:.2f} refr) max={max(diffs) / 1000:.2f}ms")
    outliers(out, d, ts, win, frames, presented, period)
    for what, at in re.findall(r"(\w[\w ]*?) at present (\d+)", meta):
        when = ts[int(at)] / 1e6 if int(at) < len(ts) else -1
        out.append(f"EVENT {what} at present {at} t={when:.2f}s")
    events(r, out, frames, presented, warm, refresh, period)
    r["lines"] = out
    return r


def grid(r, out, pin, piv, frames, presented, rate, display_hz, minutes):
    """The screen intervals on the refresh grid: empty refreshes and off-pattern intervals.

    A one-second window holding an interval more than 1 ms off the refresh
    grid ran on the half-refresh grid (the adaptive path of a ProMotion
    panel, when the clock is slower than the panel); every other window on
    the refresh grid. An interval is off-pattern when its length in grid
    units is neither of the two whole numbers the clock's period lies
    between. An empty refresh is a refresh-grid interval's units past the
    first: a refresh that showed no new frame.
    """
    refresh = 1e6 / display_hz
    period = 1e6 / rate
    t = 0.0
    at = []
    for x in piv:
        t += x
        at.append(t)
    offgrid = [abs(x / refresh - round(x / refresh)) * refresh > 1000 for x in piv]
    winidx = [int(a // 1e6) for a in at]
    a_win = {w for w, o in zip(winidx, offgrid) if o}
    reg = ["A" if w in a_win else "F" for w in winidx]
    slips = []
    hi_cnt = 0
    n_reg = {"A": 0, "F": 0}
    hist = {}
    for i, x in enumerate(piv):
        g_name = reg[i] if rate < display_hz else "F"
        g = refresh / 2 if g_name == "A" else refresh
        ratio = period / g
        lo_u, hi_u = (math.floor(ratio + 1e-9), math.floor(ratio + 1e-9) + 1) if ratio >= 1 else (1, 1)
        if abs(ratio - round(ratio)) < 1e-3 and ratio >= 1:
            lo_u = hi_u = round(ratio)
        u = max(1, round(x / g))
        hist[(g_name, u)] = hist.get((g_name, u), 0) + 1
        n_reg[g_name] += 1
        if u == hi_u and hi_u != lo_u:
            hi_cnt += 1
        if u < lo_u or u > hi_u:
            slips.append((i, u, lo_u, hi_u))
    exp_hi = 0.0
    for g_name in ("A", "F"):
        g = refresh / 2 if g_name == "A" else refresh
        ratio = period / g
        share = n_reg[g_name] / len(piv)
        if ratio >= 1 and abs(ratio - round(ratio)) >= 1e-3:
            exp_hi += share * rate * 60 * (ratio - math.floor(ratio + 1e-9))
    longs = [s for s in slips if s[1] > s[3]]
    shorts = [s for s in slips if s[1] < s[2]]
    idx = sorted(s[0] for s in slips)
    clusters = []
    for k, i in enumerate(idx):
        if k == 0 or at[i] - at[idx[k - 1]] >= 1e6:
            clusters.append([at[i], 0])
        clusters[-1][1] += 1
    sizes = sorted((c[1] for c in clusters), reverse=True)
    out.append(
        f"SCREEN p50={pct(piv, 50) / 1000:.3f} p99={pct(piv, 99) / 1000:.3f} max={max(piv) / 1000:.3f} ms; "
        f"grid half={n_reg['A'] / len(piv) * 100:.0f}% full={n_reg['F'] / len(piv) * 100:.0f}%; "
        f"units={dict(sorted(hist.items()))}")
    doubles = sum(n for (g_name, u), n in hist.items() if g_name == "F" and u >= 2)
    empty = sum(n * (u - 1) for (g_name, u), n in hist.items() if g_name == "F" and u >= 2)
    r["empty_per_min"] = empty / minutes
    r["offpattern_per_min"] = len(slips) / minutes
    out.append(f"FULL-GRID double-or-longer intervals/min={doubles / minutes:.1f} "
               f"empty refreshes/min={empty / minutes:.1f}")
    for (i, u, lo_u, hi_u) in slips[:12]:
        s = pin[i + 1][0]
        around = [f"{x}:{(presented[x][2] - frames[x]['tick']) / 1000:.1f}"
                  for x in range(s - 2, s + 3) if x in presented and x in frames]
        out.append(f"  SLIP t={at[i] / 1e6:.2f}s seq={s} units={u} nominal={lo_u}-{hi_u} "
                   f"t2s(seq:ms)={around} outs={frames.get(s, {}).get('out')}")
    out.append(
        f"OFFPATTERN long/min={len(longs) / minutes:.1f} short/min={len(shorts) / minutes:.1f} "
        f"total/min={len(slips) / minutes:.1f}; hi-unit/min={hi_cnt / minutes:.1f} expected={exp_hi:.1f}; "
        f"clusters={len(clusters)} single={sum(1 for s in sizes if s == 1)} largest={sizes[:6]}")


def outliers(out, d, ts, win, frames, presented, period):
    """The `Present` calls that took more than one and a half clock periods, split into their parts."""
    path = d / "parts-us.txt"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        k, pump, call, now = line.split()
        k, pump, call, now = int(k), float(pump), float(call), float(now)
        total = now - ts[k - 1]
        if total <= period * 1.5 + 2000:
            continue
        s = win[k - 1] if k - 1 < len(win) else None
        fr = frames.get(s, {}) if s is not None else {}
        around = [f"{x}:{frames.get(x, {}).get('late', '-')}" for x in range(s - 2, s + 3)] if s else []
        out.append(
            f"OUTLIER i={k} t={now / 1e6:.3f}s total={total / 1000:.1f}ms pump={pump / 1000:.1f} "
            f"call={call / 1000:.1f} other={(total - pump - call) / 1000:.1f} seq={s} "
            f"outs={fr.get('out')} late(seq:us)={around} presented_iv={presented.get(s, (None,))[0]}")


def events(r, out, frames, presented, warm, refresh, period):
    """Display events over the whole clocked run, and whether tick-to-screen came back after each.

    An event is a screen interval of one and a half frame intervals or more
    (the longer of the refresh and the clock's period), those less than
    0.2 s apart joined. Times run from the first clocked frame's screen time,
    so the warm-up's events count too: the first display event falls into
    it. Per event: tick-to-screen's median over the two seconds before it
    (pre), its peak until half a second after it, and the first quarter
    second after it whose median is within 1 ms of pre, timed from the
    event's start.
    """
    tick = {s: f["tick"] for s, f in frames.items() if "released" in f["out"]}
    pres = {s: p[2] for s, p in presented.items()}
    frame_iv = max(refresh, period)
    seqs = sorted(tick)
    win = [s for s in seqs if s in pres]
    r["events"] = []
    r["events_summary"] = None
    if not win:
        return
    t0 = pres[win[0]]
    measured_from = [s for s in seqs[warm:] if s in pres]
    warm_t = (pres[min(measured_from)] - t0) / 1e6 if measured_from else float("nan")
    pts = [((pres[s] - t0) / 1e6, (pres[s] - tick[s]) / 1000) for s in win]
    groups = []
    for i in range(len(win) - 1):
        ta, tb = pts[i][0], pts[i + 1][0]
        if (tb - ta) * 1e6 >= 1.5 * frame_iv:
            unshown = win[i + 1] - win[i] - 1
            if groups and ta - groups[-1][1] < 0.2:
                groups[-1][1] = tb
                groups[-1][2] += 1
                groups[-1][3] += unshown
            else:
                groups.append([ta, tb, 1, unshown])
    by_time = sorted(pts)
    times = [t for t, _ in by_time]
    values = [v for _, v in by_time]

    def span(a, b, b_inclusive=False):
        """The tick-to-screen values whose screen time lies in [a, b), or [a, b] when asked."""
        end = bisect.bisect_right(times, b) if b_inclusive else bisect.bisect_left(times, b)
        return values[bisect.bisect_left(times, a):end]

    def median(xs):
        """The median of `xs`, NaN for none."""
        return statistics.median(xs) if xs else float("nan")

    end_t = pts[-1][0]
    first = median(span(-math.inf, 1.0))
    tail = median(span(end_t - 2.0, math.inf))
    rec_times = []
    not_rec = 0
    for start, stop, n, unshown in groups:
        pre_values = span(start - 2.0, start - 0.05)
        event = {"start": start, "stop": stop, "long": n, "unshown": unshown, "warm_up": start < warm_t}
        r["events"].append(event)
        if not pre_values:
            event["verdict"] = "no pre window"
            continue
        pre = statistics.median(pre_values)
        inside = span(start, stop + 0.5, b_inclusive=True)
        peak = max(inside) if inside else pre
        rec = None
        b = stop
        while b < end_t:
            vals = span(b, b + 0.25)
            if vals and statistics.median(vals) <= pre + RECOVERED_MS:
                rec = b - start
                break
            b += 0.05
        event.update(pre=pre, peak=peak, recovered=rec)
        if peak <= pre + RECOVERED_MS:
            event["verdict"] = "no rise"
        elif rec is None:
            event["verdict"] = f"NOT recovered; end level {tail:.1f}"
            not_rec += 1
        else:
            event["verdict"] = f"recovered in {rec:.2f} s"
            rec_times.append(rec)
    r["events_summary"] = {
        "count": len(groups), "recovered": len(rec_times), "not_recovered": not_rec,
        "median_s": statistics.median(rec_times) if rec_times else None,
        "max_s": max(rec_times) if rec_times else None,
        "first_ms": first, "last_ms": tail, "seconds": end_t, "measured_from": warm_t,
    }
    rt = (f"median {statistics.median(rec_times):.2f} max {max(rec_times):.2f} s" if rec_times else "-")
    out.append(f"EVENTS {len(groups)} in {end_t:.0f} s (measured from {warm_t:.1f} s); "
               f"rises recovered {len(rec_times)} ({rt}), not recovered {not_rec}; "
               f"t2s first 1 s {first:.1f} ms, last 2 s {tail:.1f} ms")
    out.extend("  " + event_line(e) for e in r["events"][:EVENTS_LISTED])
    series = []
    b = 0.0
    while b < end_t:
        vals = span(b, b + 2.0)
        if vals:
            series.append(f"{statistics.median(vals):.0f}")
        b += 2.0
    out.append("T2S median per 2 s (ms): " + " ".join(series))


def event_line(e):
    """One display event as its summary line, marked when it fell into the warm-up."""
    mark = " (warm-up)" if e["warm_up"] else ""
    if "pre" not in e:
        return f"EVENT t={e['start']:.2f}s long={e['long']}: {e['verdict']}{mark}"
    return (f"EVENT t={e['start']:.2f}-{e['stop']:.2f}s long={e['long']} unshown={e['unshown']} "
            f"pre={e['pre']:.1f} peak={e['peak']:.1f} ms: {e['verdict']}{mark}")


# --- running -----------------------------------------------------------------


def busy_processes():
    """The processes above BUSY_PERCENT of a core, this one and `ps` aside, busiest first.

    `ps` reports a decaying average of the last minute, so a process that
    just went quiet still shows; the report names what it saw rather than
    deciding for the reader.
    """
    listing = subprocess.run(["ps", "-A", "-o", "pid=,pcpu=,comm="], capture_output=True,
                             text=True, check=False).stdout
    busy = []
    for line in listing.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, cpu, command = int(parts[0]), float(parts[1]), parts[2]
        if pid == os.getpid() or command.endswith("/ps") or command == "ps":
            continue
        if cpu > BUSY_PERCENT:
            busy.append((cpu, command, pid))
    return sorted(busy, reverse=True)


def winedbg_processes():
    """The `winedbg` processes running: a Wine process crashed."""
    found = subprocess.run(["pgrep", "-lf", "winedbg"], capture_output=True, text=True, check=False)
    return [line for line in found.stdout.splitlines() if line.strip()]


def app_pid(pattern):
    """The newest process matching `pattern` that is an app the window server knows, or None.

    The pattern also matches this script's own command line and the Wine
    loader before it has a window; only the process that owns the probe's
    window is registered with Launch Services.
    """
    found = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True, check=False)
    for pid in reversed(found.stdout.split()):
        asn = subprocess.run(["lsappinfo", "find", f"pid={pid}"], capture_output=True, text=True,
                             check=False).stdout.strip()
        if asn:
            return int(pid)
    return None


def front_pid():
    """The pid of the frontmost app, or None."""
    asn = subprocess.run(["lsappinfo", "front"], capture_output=True, text=True, check=False).stdout.strip()
    info = subprocess.run(["lsappinfo", "info", asn], capture_output=True, text=True, check=False).stdout
    m = re.search(r"pid = (\d+)", info)
    return (int(m.group(1)), info.splitlines()[0][:60] if info else "") if m else (None, "")


def set_front(pid, log):
    """Make the app of `pid` frontmost through System Events."""
    script = (f'tell application "System Events" to set frontmost of '
              f"(first process whose unix id is {pid}) to true")
    done = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        log(f"osascript failed: {done.stderr.strip()}")


def keep_front(pattern, log, stop, wait_for=600.0):
    """Wait for the app matching `pattern`, make it frontmost and keep it there until `stop` is set.

    Logs `FRONT` or `NOT-FRONT(<pid> <app>)` every FRONT_POLL seconds and
    makes the probe frontmost again after a `NOT-FRONT`.
    """
    deadline = time.monotonic() + wait_for
    pid = None
    while not stop.is_set() and time.monotonic() < deadline:
        pid = app_pid(pattern)
        if pid:
            break
        stop.wait(0.5)
    if not pid:
        log(f"no app matching {pattern}")
        return
    log(f"pid {pid}")
    stop.wait(2.0)
    set_front(pid, log)
    while not stop.wait(FRONT_POLL):
        if subprocess.run(["kill", "-0", str(pid)], capture_output=True, check=False).returncode != 0:
            log("process gone")
            return
        front, app = front_pid()
        if front == pid:
            log("FRONT")
        else:
            log(f"NOT-FRONT({front} {app}); made frontmost again")
            set_front(pid, log)


class FrontLog:
    """The front helper's lines, timestamped, in a file and in memory with their monotonic time."""

    def __init__(self, path):
        self.path = path
        self.lines = []
        self.lock = threading.Lock()

    def __call__(self, text):
        line = f"{time.strftime('%H:%M:%S')} {text}"
        with self.lock:
            self.lines.append((time.monotonic(), line))
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def wine_env(args, rundir, dlls):
    """The environment of one run: its prefix, its layer directory, its log and its quiet Metal."""
    env = dict(os.environ)
    env.update(WINEPREFIX=args.prefix, WINEDEBUG="", MTL_DEBUG_LAYER="0", MTL_HUD_ENABLED="0",
               FEX_DYNAMICL1CACHE="0", RUST_LOG=args.log_filter,
               MTLD3D_CONFIG=f"{args.config};log.dir=Z:{Path(rundir).resolve()}")
    env.pop("MTL_CAPTURE_ENABLED", None)
    env.pop("WINEDLLPATH", None)
    if dlls:
        env["WINEDLLPATH"] = dlls
    return env


def stop_wine(args):
    """End the run's Wine session, so the next run starts one of its own."""
    server = str(Path(args.wine).parent / "wineserver")
    if not os.access(server, os.X_OK):
        return
    env = dict(os.environ, WINEPREFIX=args.prefix)
    subprocess.run([server, "-k"], env=env, capture_output=True, check=False)
    try:
        subprocess.run([server, "-w"], env=env, capture_output=True, check=False, timeout=30)
    except subprocess.TimeoutExpired:
        pass


def list_cases(args, out):
    """The case names the probe knows, from its own `--list`."""
    listing = out / "cases.txt"
    with open(listing, "w") as f:
        done = subprocess.run([args.wine, args.exe, "--list"], env=wine_env(args, out, None),
                              stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                              check=False, timeout=RUN_TIMEOUT)
    stop_wine(args)
    names = [line.strip() for line in listing.read_text().splitlines() if line.strip()]
    if done.returncode != 0:
        sys.exit(f"clock-measure: `clock_measure.exe --list` ended with {done.returncode}:\n"
                 + "\n".join(names))
    return names


def run_one(args, index, total, round_, case, leg, out):
    """Run `case` once on `leg` into a directory of its own, and judge what it left."""
    name, stamp, dlls = leg
    rundir = out / "runs" / f"{index:02d}-{case}-{name}"
    if rundir.exists():
        shutil.rmtree(rundir)
    rundir.mkdir(parents=True)
    status = {"index": index, "round": round_, "case": case, "leg": name, "expected_stamp": stamp,
              "errors": [], "flags": []}
    busy = busy_processes()
    status["busy"] = [f"{cpu:.0f}% {command} ({pid})" for cpu, command, pid in busy]
    (rundir / "cpu-before.txt").write_text("".join(line + "\n" for line in status["busy"]))
    if busy:
        status["flags"].append("busy: " + ", ".join(status["busy"][:3]))
    log = FrontLog(rundir / "front.txt")
    stop = threading.Event()
    helper = threading.Thread(target=keep_front, args=(Path(args.exe).name, log, stop), daemon=True)
    helper.start()
    started = time.monotonic()
    with open(rundir / "wine.txt", "w") as f:
        proc = subprocess.Popen([args.wine, args.exe, case], env=wine_env(args, rundir, dlls),
                                stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
        try:
            status["exit"] = proc.wait(timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            proc.kill()
            status["exit"] = proc.wait()
            status["errors"].append(f"killed after {RUN_TIMEOUT} s")
    ended = time.monotonic()
    status["seconds"] = round(ended - started, 1)
    stop.set()
    helper.join(timeout=30)
    stop_wine(args)
    if status["exit"] != 0:
        status["errors"].append(f"exit {status['exit']}")
    status["winedbg"] = winedbg_processes()
    if status["winedbg"]:
        status["errors"].append("winedbg: " + "; ".join(status["winedbg"]))
    # The last poll before the probe ends can find its window already gone
    # while the process still tears down; that sample says nothing of the run.
    lost = [line for at, line in log.lines
            if ("NOT-FRONT" in line and at < ended - FRONT_POLL - 1) or "no app matching" in line]
    status["front_samples"] = sum(1 for _, line in log.lines if line.endswith(" FRONT"))
    status["front_lost"] = len(lost)
    if lost:
        status["flags"].append(f"not frontmost {len(lost)}x")
    result = None
    if check_one_case(status, rundir, case):
        try:
            result = analyze(rundir)
        except AnalysisError as error:
            status["errors"].append(str(error))
    if result:
        (rundir / "summary.txt").write_text("\n".join(result["lines"]) + "\n")
        status["stamp"] = result["stamp"]
        if stamp and result["stamp"] != stamp:
            status["errors"].append(f"loaded {result['stamp']}, the {name} leg is {stamp}")
    (rundir / "run.json").write_text(json.dumps(status, indent=1) + "\n")
    verdict = "; ".join(status["errors"] + status["flags"]) or "ok"
    t2s = result["t2s"] if result else None
    shown = f"t2s p50 {t2s[0]:.2f} ms" if t2s else "no t2s"
    print(f"[{index + 1}/{total}] {case} {name}: {status['seconds']:.0f} s, {shown}; {verdict}", flush=True)
    return status


def check_one_case(status, rundir, case):
    """Fail a run that measured anything but the one case it was asked for; whether to read it.

    One process runs one case, which it takes by its exact name, writes
    one `meta.txt` naming it and the layer one log; a second log or another
    name means another case or process wrote into the directory. A run of
    two logs has no numbers to read.
    """
    meta = rundir / "meta.txt"
    if meta.exists():
        named = re.match(r"case (\S+)", meta.read_text())
        if not named or named.group(1) != case:
            status["errors"].append(f"meta.txt names {named.group(1) if named else 'no case'}, not {case}")
    logs = sorted(p.name for p in rundir.glob("*.log"))
    if len(logs) > 1:
        status["errors"].append(f"{len(logs)} layer logs, one per run expected: {logs}")
        return False
    return True


def command_run(args):
    """Run every case on every leg into `--out`, ABBA, and report; the runs of an earlier batch there go."""
    out = Path(args.out)
    shutil.rmtree(out / "runs", ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    legs = [(leg[0], (leg[1] if len(leg) > 1 else "") or None, (leg[2] if len(leg) > 2 else "") or None)
            for leg in args.leg]
    if len({leg[0] for leg in legs}) != len(legs):
        sys.exit(f"clock-measure: two legs share a name: {[leg[0] for leg in legs]}")
    known = list_cases(args, out)
    cases = args.cases.split()
    unknown = [c for c in cases if c not in known]
    if unknown or not cases:
        sys.exit(f"clock-measure: no case {unknown}; the probe knows: {' '.join(known)}")
    plan = []
    for round_ in range(args.rounds):
        for case in cases:
            order = legs if len(plan) % (2 * len(legs)) == 0 else list(reversed(legs))
            plan.extend((round_, case, leg) for leg in order)
    (out / "plan.json").write_text(json.dumps(
        {"legs": legs, "cases": cases, "rounds": args.rounds, "wine": args.wine, "prefix": args.prefix,
         "config": args.config, "log_filter": args.log_filter,
         "runs": [[r, c, leg[0]] for r, c, leg in plan]}, indent=1) + "\n")
    failed = 0
    for index, (round_, case, leg) in enumerate(plan):
        if winedbg_processes():
            print(f"clock-measure: winedbg is running before run {index + 1}; stopping", flush=True)
            failed += 1
            break
        status = run_one(args, index, len(plan), round_, case, leg, out)
        if status["errors"]:
            failed += 1
        if status["winedbg"]:
            print("clock-measure: a Wine process crashed (winedbg is up); stopping", flush=True)
            break
    report = command_report(argparse.Namespace(dir=str(out)))
    sys.exit(1 if failed or report else 0)


# --- reporting ---------------------------------------------------------------


def fmt(value, spec):
    """`value` in `spec`, or `-` when there is none."""
    return "-" if value is None else format(value, spec)


def table_row(status, r):
    """One row of the report: a run's numbers and its flags."""
    flags = "; ".join(status.get("errors", []) + status.get("flags", [])) or ""
    if r is None:
        return f"| {status['case']} | {status['leg']} | {status['index'] + 1} | " + " | ".join(
            ["-"] * 7) + f" | {flags} |"
    drops = " ".join(f"{k}={v:.1f}" for k, v in r["drops_per_min"].items()) or "0"
    t2s = "/".join(f"{x:.2f}" for x in r["t2s"]) if r["t2s"] else "-"
    ev = r["events_summary"]
    if ev:
        times = (f" ({ev['median_s']:.2f}/{ev['max_s']:.2f} s)" if ev["recovered"] else "")
        warm_up = sum(1 for e in r["events"] if e["warm_up"])
        events_cell = (f"{ev['count']} ({warm_up} in warm-up): {ev['recovered']} back{times}, "
                       f"{ev['not_recovered']} not")
    else:
        events_cell = "-"
    return (f"| {status['case']} | {status['leg']} | {status['index'] + 1} | {r['display_hz']:g} | "
            f"{r['ppm']:+.2f} | {drops} | {fmt(r['empty_per_min'], '.1f')} | "
            f"{fmt(r['offpattern_per_min'], '.1f')} | {t2s} | {events_cell} | {flags} |")


def command_report(args):
    """Print the per-case table of a batch directory and write it to its `report.md`; the failed runs."""
    out = Path(args.dir)
    plan = json.loads((out / "plan.json").read_text())
    statuses = sorted((json.loads(p.read_text()) for p in (out / "runs").glob("*/run.json")),
                      key=lambda s: s["index"])
    lines = [f"# Present clock: {out.name}", ""]
    for name, stamp, dlls in plan["legs"]:
        lines.append(f"- {name}: {stamp or 'unstamped'}" + (f", layer from `{dlls}`" if dlls else ""))
    lines += [f"- Wine: `{plan['wine']}`, prefix `{plan['prefix']}`",
              f"- configuration: `{plan['config']}`", ""]
    lines += ["| case | leg | run | panel Hz | Present ppm | drops/min | empty refreshes/min | "
              "off-pattern/min | tick-to-screen p50/p99/max ms | display events: back to pre (median/max), not | flags |",
              "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- | --- |"]
    details = []
    failed = 0
    by_case = {}
    for status in statuses:
        by_case.setdefault(status["case"], []).append(status)
    for case in plan["cases"]:
        for status in by_case.get(case, []):
            rundir = next((out / "runs").glob(f"{status['index']:02d}-*"))
            try:
                r = analyze(rundir)
            except AnalysisError as error:
                r = None
                if not status["errors"]:
                    status["errors"].append(str(error))
            if status["errors"]:
                failed += 1
            lines.append(table_row(status, r))
            if r and r["events"]:
                details.append(f"### {case}, {status['leg']}, run {status['index'] + 1} "
                               f"(measured from {r['events_summary']['measured_from']:.1f} s)")
                details.append("")
                details.extend(f"- {event_line(e)}" for e in r["events"][:EVENTS_LISTED])
                if len(r["events"]) > EVENTS_LISTED:
                    details.append(f"- and {len(r['events']) - EVENTS_LISTED} more; summary.txt lists them")
                details.append("")
    missing = len(plan["runs"]) - len(statuses)
    if missing:
        lines += ["", f"{missing} of {len(plan['runs'])} planned runs did not run."]
    if details:
        lines += ["", "## Display events", ""] + details
    text = "\n".join(lines).rstrip() + "\n"
    (out / "report.md").write_text(text)
    print(text, end="")
    print(f"clock-measure: report in {out / 'report.md'}")
    return failed or missing


def command_analyze(args):
    """Print the summary of each run directory."""
    for d in args.dirs:
        try:
            print("\n".join(analyze(d)["lines"]))
        except AnalysisError as error:
            print(f"clock-measure: {error}", file=sys.stderr)
            return 1
    return 0


def command_front(args):
    """Keep the app matching the pattern frontmost for the given seconds, logging to a file."""
    log = FrontLog(Path(args.log))
    stop = threading.Event()
    timer = threading.Timer(args.seconds, stop.set)
    timer.start()
    keep_front(args.pattern, log, stop, wait_for=args.seconds)
    timer.cancel()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run cases on one or two legs and report")
    run.add_argument("--out", required=True, help="the batch directory")
    run.add_argument("--wine", required=True, help="the Wine loader")
    run.add_argument("--prefix", required=True, help="the configured prefix")
    run.add_argument("--exe", required=True, help="clock_measure.exe, alone in its directory")
    run.add_argument("--cases", required=True, help="space-separated case names")
    run.add_argument("--rounds", type=int, default=1, help="how often each case runs per leg")
    run.add_argument("--config", required=True, help="MTLD3D_CONFIG before the run's log.dir")
    run.add_argument("--log-filter", required=True, help="RUST_LOG of the probe")
    run.add_argument("--leg", nargs="+", action="append", required=True,
                     metavar="NAME [STAMP [DLLDIR]]",
                     help="a leg: its name, the build stamp its log must carry, its WINEDLLPATH")
    report = sub.add_parser("report", help="the table of a batch directory")
    report.add_argument("dir")
    analyze_parser = sub.add_parser("analyze", help="the full summary of run directories")
    analyze_parser.add_argument("dirs", nargs="+")
    front = sub.add_parser("front", help="keep a Wine app frontmost")
    front.add_argument("pattern")
    front.add_argument("seconds", type=float)
    front.add_argument("log")
    args = parser.parse_args()
    if args.command == "run":
        command_run(args)
    elif args.command == "report":
        sys.exit(1 if command_report(args) else 0)
    elif args.command == "analyze":
        sys.exit(command_analyze(args))
    else:
        sys.exit(command_front(args))


if __name__ == "__main__":
    main()
