#!/usr/bin/env python3
"""Check the NotProton plugin: the archive's layout and the update script.

Every test installs a version packed by scripts/bundle-notproton.sh into a
support folder of its own under a temporary HOME, and points a copy of the
installed update.sh at a server on the loopback interface and at a stand-in
for osascript, which plays window.js without a window. Nothing reaches GitHub,
NotProton or the user's own folder.

NOTPROTON_ARCHIVE=<mtld3d-notproton.tar.xz> also checks that archive, which is
how CI checks the one a release carries.
"""

import fcntl
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest

SCRIPTS = Path(__file__).resolve().parent
PACK = SCRIPTS / "bundle-notproton.sh"
ASSET = "mtld3d-notproton.tar.xz"
SUPPORT = Path("Library/Application Support/notproton")

# What a version's folder holds, and the bundle file each binary comes from.
BINARIES = {
    "stage32/d3d8.dll": "native/i386-windows/d3d8.dll",
    "stage32/d3d9.dll": "native/i386-windows/d3d9.dll",
    "stage64/d3d9.dll": "native/aarch64-windows/d3d9.dll",
    "variant/aarch64-unix/mtld3d.so": "wine/aarch64-unix/mtld3d.so",
    "variant/aarch64-windows/mtld3d.dll": "wine/aarch64-windows/mtld3d.dll",
    "variant/i386-windows/mtld3d.dll": "wine/i386-windows/mtld3d.dll",
}
TEXTS = ("LICENSE", "plugin.conf", "update.sh", "variant.conf", "window.js")
# What the install command unpacks.
FOLDERS = ("mtld3d", "plugins", "variants")
EXECUTABLES = ("update.sh", "variant/aarch64-unix/mtld3d.so")
OLD, NEW = "v1.9.0", "v1.10.0"


# What window.js does, with the user's answer in $HOME/answer: "Install", "wait"
# to leave the question open until it changes, or anything else to close it.
WINDOW = r"""#!%s -I
import os, pathlib, shutil, sys, time

language, kind, script, folder, front = sys.argv[1:]
assert (language, kind) == ("-l", "JavaScript") and os.path.exists(script)
home, folder, front = pathlib.Path(os.environ["HOME"]), pathlib.Path(folder), pathlib.Path(front)
parent, shown = os.getppid(), ""
while os.getppid() == parent and not (home / "close").exists():
    state = (folder / "state").read_text()
    if state != shown:
        shown = state
        with open(home / "window", "a") as log:
            log.write(" ".join(state.splitlines()) + "\n")
    answer = (home / "answer").read_text().strip()
    if state.startswith("ask") and answer == "Install":
        (folder / "install").touch()
    elif state.startswith("done") or state.startswith("ask") and answer != "wait":
        break
    if front.exists():
        front.unlink()
        with open(home / "window", "a") as log:
            log.write("front\n")
    time.sleep(0.01)
shutil.rmtree(folder)
"""


def pack(directory, version):
    """Pack a plugin archive of `version` whose binaries name that version."""
    bundle = directory / f"bundle-{version}"
    for source in {*BINARIES.values(), "LICENSE"}:
        path = bundle / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{source} of {version}\n" * 2000)
    archive = directory / f"{version}.tar.xz"
    subprocess.run([PACK, bundle, version, directory / f"stage-{version}", archive], check=True)
    return archive.read_bytes()


def rows(plugin):
    """The rows of a plugin.conf: each one's (field, value) list by its id."""
    found = {}
    for line in plugin.splitlines():
        if line.startswith("["):
            row = found.setdefault(line[1:-1], [])
        elif line and not line.startswith("#"):
            field, value = line.split("=", 1)
            row.append((field.strip(), value.strip()))
    return found


def heading(version: str) -> str:
    """The section's heading on a game's page."""
    return f"Graphics: mtld3d ({version})"


def environment(found, *switches):
    """The variables NotProton sets: the rows that are on in their order, the last one winning."""
    lines = [value for name in found if name in switches for field, value in found[name] if field == "env"]
    return dict(line.split("=", 1) for line in lines)


def rewrite(archive, edit):
    """The archive with its (member, data) list passed through `edit`."""
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        members = [(m, tar.extractfile(m).read() if m.isfile() else None) for m in tar]
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:xz", format=tarfile.GNU_FORMAT) as tar:
        for member, data in edit(members):
            tar.addfile(member, io.BytesIO(data) if data is not None else None)
    return out.getvalue()


def entry(name, data=b"evil\n", kind=tarfile.REGTYPE, link=""):
    member = tarfile.TarInfo(name)
    member.type, member.linkname, member.mode = kind, link, 0o755
    member.uname, member.gname = "root", "wheel"
    member.size = len(data) if kind == tarfile.REGTYPE else 0
    return member, data if kind == tarfile.REGTYPE else None


class Server(http.server.ThreadingHTTPServer):
    """GitHub's two URLs, with a failure to act out in `mode`."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.release, self.archive, self.mode, self.requests = b"{}", b"", "", []
        self.reached = threading.Event()

    def handle_error(self, request, client_address):
        """A client that went away is what the interrupted downloads are about."""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        server = self.server
        server.requests.append(self.path)
        api = self.path == "/latest"
        body = server.release if api else server.archive
        if server.mode == ("api-hangs" if api else "archive-hangs"):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            server.reached.set()
            time.sleep(60)
            return
        if server.mode == ("api-fails" if api else "archive-fails"):
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[: len(body) // 2] if server.mode == "truncated" and not api else body)


class PluginTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        packed = tempfile.TemporaryDirectory(prefix="mtld3d-notproton-pack-")
        cls.addClassCleanup(packed.cleanup)
        cls.old = pack(Path(packed.name), OLD)
        cls.new = pack(Path(packed.name), NEW)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="mtld3d-notproton-")
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve() / "home"
        self.root = self.home / SUPPORT
        self.base = self.root / "mtld3d"
        self.window = self.home / "window"
        self.answer = self.home / "answer"
        self.close = self.home / "close"
        self.temporary = self.home / "tmp"
        self.root.mkdir(parents=True)
        self.temporary.mkdir()
        self.osascript = self.home / "osascript"
        self.osascript.write_text(WINDOW % sys.executable)
        self.osascript.chmod(0o755)
        # No download goes through the user's curl settings.
        (self.home / ".curlrc").write_text('proxy = "http://127.0.0.1:1"\n')
        self.server = Server()
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.offer(NEW, self.new)

        # Files of others beside ours, which nothing here may touch.
        for name in ("plugins/other.conf", "variants/other.conf", "other/file", "settings.json"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{name}\n")
        self.others = self.other_files()
        self.unpack(self.old)

    # Setting up a run.

    def offer(self, tag, archive, **changes):
        """Serve `archive` as the plugin of the latest release, `tag`."""
        asset = {"name": ASSET, "label": None, "digest": "sha256:" + hashlib.sha256(archive).hexdigest()}
        asset.update(changes)
        self.server.archive = archive
        self.server.release = json.dumps(
            {"tag_name": tag, "body": None, "assets": [{"name": "mtld3d.tar.xz", "digest": None}, asset]}
        ).encode()

    def unpack(self, archive):
        """Install as INSTALL.md says, then point update.sh at the stand-ins."""
        subprocess.run(["tar", "-xJf", "-", "-C", self.root, *FOLDERS], input=archive, check=True)
        self.patch(lambda text: text)

    def patch(self, edit):
        """Edit the installed update.sh, with its constants set for the test."""
        script = self.base / "current/update.sh"
        text = script.read_text()
        address = f"http://127.0.0.1:{self.server.server_address[1]}"
        for name, value in {
            "API": f"{address}/latest",
            "DOWNLOADS": f"{address}/download",
            "PROTOCOLS": "'=http'",
            "OSASCRIPT": f"'{self.osascript}'",
        }.items():
            text, count = re.subn(rf"(?m)^{name}=.*$", f"{name}={value}", text)
            self.assertEqual(count, 1, name)
        script.write_text(edit(text))

    def command(self, *arguments):
        """Start update.sh; every process it leaves behind holds `self.alive` open."""
        self.alive, held = os.pipe()
        self.addCleanup(os.close, self.alive)
        # Above the descriptors a shell script names.
        inherited = fcntl.fcntl(held, fcntl.F_DUPFD, 50)
        os.close(held)
        try:
            return subprocess.Popen(
                [self.base / "current/update.sh", *arguments],
                env={"HOME": str(self.home), "PATH": "/nonexistent", "TMPDIR": str(self.temporary)},
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                pass_fds=(inherited,),
            )
        finally:
            os.close(inherited)

    def click(self, answer=None):
        """Click a button of the plugin, for a user who answers with `answer`."""
        self.window.unlink(missing_ok=True)
        self.close.unlink(missing_ok=True)
        self.answer.write_text(f"{answer or ''}\n")
        return self.command("button", "400", "NOTPROTON_MTLD3D_CHECK", "0")

    def button(self, answer=None):
        """Click a button and return what the window asked and ended with."""
        self.assertEqual(self.click(answer).wait(60), 0)
        self.settle()
        said = [line.partition(" ") for line in self.shown()]
        return [text for kind, _, text in said if kind != "busy"]

    def shown(self):
        return self.window.read_text().splitlines() if self.window.exists() else []

    def wait_for(self, line):
        """Wait until the window shows `line`."""
        end = time.monotonic() + 20
        while line not in self.shown():
            self.assertLess(time.monotonic(), end, f"{line!r} is not in {self.shown()}")
            time.sleep(0.01)

    def game_ends(self):
        """Run the postexit hook and wait for what it left in the background."""
        before = self.shown()
        started = time.monotonic()
        self.assertEqual(self.command("postexit", "0", "/game.exe").wait(10), 0)
        self.assertLess(time.monotonic() - started, 5, "NotProton waits for the hook")
        self.settle()
        self.assertEqual(self.shown(), before, "a background check shows nothing")

    def settle(self):
        """Wait until every process of the last run is gone."""
        self.assertTrue(select.select([self.alive], [], [], 60)[0], "a process is left")

    # What a run left behind.

    def other_files(self):
        ours = (self.base, self.root / "plugins/mtld3d.conf", self.root / "variants/mtld3d.conf")
        return {
            str(path): path.read_bytes()
            for path in sorted(self.home.rglob("*"))
            if path.is_file()
            and path not in (self.window, self.answer, self.close)
            and not any(path == mine or mine in path.parents for mine in ours)
        }

    def assert_works(self, version, row=None):
        """NotProton finds all of `version`, and the Updates row offers `row`, or a check without one."""
        self.assertEqual(os.readlink(self.base / "current"), version)
        for name, source in BINARIES.items():
            text = (self.base / "current" / name).read_text()
            self.assertTrue(text.startswith(f"{source} of {version}\n"), name)
        plugin = (self.root / "plugins/mtld3d.conf").read_text()
        variant = (self.root / "variants/mtld3d.conf").read_text()
        for path in re.findall(rf"(?m)= ({re.escape(str(SUPPORT))}/.+)$", plugin + variant):
            self.assertTrue((self.home / path).exists(), path)
        found = rows(plugin)
        for name, fields in found.items():
            # The main switch has none: NotProton's list for all games would show it as the description.
            group = None if name == "NOTPROTON_MTLD3D" else heading(version)
            self.assertEqual(dict(fields).get("group"), group, name)
        order = list(found)
        self.assertEqual(order[:1] + order[-2:], ["NOTPROTON_MTLD3D", "NOTPROTON_MTLD3D_CHECK", "NOTPROTON_MTLD3D_ABOUT"])
        self.assertNotIn("@VERSION@", plugin)
        buttons = {name: dict(fields)["button"] for name, fields in found.items() if "button" in dict(fields)}
        self.assertEqual(
            buttons,
            {
                "NOTPROTON_MTLD3D_CHECK": f"Update to {row}" if row else "Check for updates",
                "NOTPROTON_MTLD3D_ABOUT": "Open on GitHub",
            },
        )
        description = dict(found["NOTPROTON_MTLD3D_CHECK"])["description"]
        self.assertEqual(f"mtld3d {row} is available." in description, row is not None)
        self.assertEqual(self.other_files(), self.others)
        self.assertEqual(list(self.base.glob(".work.*")), [])
        self.assertEqual(list(self.temporary.iterdir()), [])

    def assert_refused(self):
        """An update the user asked for fails and changes nothing."""
        said = self.button("Install")
        self.assertEqual(said[-1], f"mtld3d {NEW} could not be installed. {OLD} stays installed.")
        self.assert_works(OLD, row=NEW)
        self.assertFalse((self.base / NEW).exists())

    # Installing by hand.

    def test_a_fresh_install_works(self):
        self.assert_works(OLD)

    def test_unpacking_a_newer_archive_updates_and_clears_the_update_row(self):
        self.game_ends()
        self.assert_works(OLD, row=NEW)
        self.unpack(self.new)
        self.assert_works(NEW)

    def test_an_unpack_cut_short_leaves_the_installed_version(self):
        for part in (0.3, 0.7):
            cut = self.new[: int(len(self.new) * part)]
            subprocess.run(
                ["tar", "-xJf", "-", "-C", self.root, *FOLDERS], input=cut, check=False, stderr=subprocess.DEVNULL
            )
            self.assert_works(OLD)

    # The button.

    def test_the_button_installs_after_a_confirmation(self):
        said = self.button("Install")
        self.assertEqual(
            said,
            [
                f"mtld3d {NEW} is available. You have {OLD}. Install it now?",
                f"mtld3d {NEW} is installed. Games use it from their next start."
                " The new version number only shows after you reopen the game's settings page.",
            ],
        )
        self.assertEqual(self.shown()[0], "busy Looking for a new version…")
        self.assert_works(NEW)
        self.assertTrue((self.base / OLD).is_dir(), "a game that is starting may read it")
        self.patch(lambda text: text)
        self.assertEqual(self.button(), [f"mtld3d {NEW} is up to date."])
        self.assertFalse((self.base / OLD).exists(), "the next run removes it")
        self.assert_works(NEW)

    def test_nothing_is_installed_without_a_confirmation(self):
        for answer in ("Not now", None):
            self.assertEqual(len(self.button(answer)), 1)
            self.assert_works(OLD, row=NEW)
        self.assertNotIn(f"/download/{NEW}/{ASSET}", self.server.requests)

    def test_a_release_that_is_not_newer_is_not_offered(self):
        for tag in (OLD, "v1.8.99", "v0.99.0"):
            self.offer(tag, self.new)
            self.assertEqual(self.button("Install"), [f"mtld3d {OLD} is up to date."])
            self.assert_works(OLD)

    def test_a_newer_folder_that_is_being_unpacked_stays(self):
        part = self.base / NEW / "stage64/d3d9.dll"
        part.parent.mkdir(parents=True)
        part.write_text("part\n")
        self.offer(OLD, self.old)
        self.game_ends()
        self.assertEqual(part.read_text(), "part\n")
        self.button()
        self.assertEqual(part.read_text(), "part\n")
        self.assert_works(OLD)
        self.offer(NEW, self.new)
        self.button("Install")
        self.assert_works(NEW)

    def test_only_folders_of_older_releases_are_removed(self):
        older = ("v1.8.0", "v0.99.0-3-g119c0db")
        others = ("vendor", f"{OLD}-3-g119c0db", NEW, f"{NEW}-3-g119c0db")
        for name in older + others:
            (self.base / name).mkdir()
        (self.base / "v1.0.0").symlink_to("vendor")
        self.button()
        left = {path.name for path in self.base.iterdir() if not path.name.startswith(".")}
        self.assertEqual(left, {*others, OLD, "current", "v1.0.0"})

    def test_a_version_installed_by_hand_during_the_question_stays(self):
        run = self.click("wait")
        self.wait_for(f"ask mtld3d {NEW} is available. You have {OLD}. Install it now?")
        self.unpack(self.new)
        marker = self.base / NEW / "LICENSE"
        marker.write_text("by hand\n")
        self.answer.write_text("Install\n")
        self.assertEqual(run.wait(20), 0)
        self.settle()
        self.assertEqual(self.shown()[-1], f"done mtld3d {NEW} could not be installed. {NEW} stays installed.")
        self.assertEqual(marker.read_text(), "by hand\n")

    def test_a_check_that_finds_nothing_restores_the_plugin_file(self):
        self.offer(OLD, self.old)
        plugin = self.root / "plugins/mtld3d.conf"
        shipped = plugin.read_text()
        plugin.write_text(shipped.replace("Vivid colours", "Changed"))
        self.game_ends()
        self.assertEqual(plugin.read_text(), shipped)

    def test_a_withdrawn_release_takes_its_update_row_along(self):
        self.button("Not now")
        self.assert_works(OLD, row=NEW)
        self.offer(OLD, self.old)
        self.button()
        self.assert_works(OLD)

    def test_a_development_build_is_compared_by_the_release_before_it(self):
        for version, offered in ((f"{NEW}-3-g119c0db", False), (f"{OLD}-3-g119c0db", True), ("119c0db", True)):
            with self.subTest(version=version):
                (self.base / OLD).rename(self.base / version)
                (self.base / "current").unlink()
                (self.base / "current").symlink_to(version)
                self.assertEqual(len(self.button("Not now")), 1)
                self.assertEqual("is available" in self.window.read_text(), offered)
                (self.base / version).rename(self.base / OLD)

    # The check after a game.

    def test_a_check_after_a_game_only_notes_the_release(self):
        self.game_ends()
        self.assert_works(OLD, row=NEW)
        self.assertEqual(self.server.requests, ["/latest"])

    def test_a_check_runs_at_most_once_a_day(self):
        self.game_ends()
        self.game_ends()
        self.assertEqual(len(self.server.requests), 1)
        stamp = self.base / ".last-check"
        for text in (str(int(time.time()) - 86401), str(int(time.time()) + 9999), "junk", ""):
            stamp.write_text(text)
            before = len(self.server.requests)
            self.game_ends()
            self.assertEqual(len(self.server.requests), before + 1, text)

    def test_a_failed_check_changes_nothing_and_counts_for_the_day(self):
        self.server.mode = "api-fails"
        self.game_ends()
        self.game_ends()
        self.assertEqual(len(self.server.requests), 1)
        self.assert_works(OLD)
        self.assertEqual(self.button(), [f"Could not check for a new mtld3d. {OLD} stays installed."])

    def test_a_server_that_hangs_does_not_hold_the_game_back(self):
        self.server.mode = "api-hangs"
        started = time.monotonic()
        self.game_ends()
        self.assertLess(time.monotonic() - started, 15, "the check gives up")
        self.assert_works(OLD)

    def test_a_run_beside_another_does_nothing(self):
        self.patch(lambda text: text.replace("begin 15", "begin 1"))
        with open(self.base / ".lock", "a", encoding="ascii") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.game_ends()
            self.assertIn("its folder is in use", self.button("Install")[0])
            self.patch(lambda text: text.replace("begin 1;", "begin 50;"))
            run = self.click()
            self.wait_for("busy Looking for a new version…")
            self.close.touch()
            self.assertEqual(run.wait(10), 0)
            self.settle()
        self.assertEqual(self.server.requests, [])
        self.assert_works(OLD)

    def test_a_second_click_brings_the_open_window_to_the_front(self):
        first = self.click("wait")
        alive = self.alive
        question = f"ask mtld3d {NEW} is available. You have {OLD}. Install it now?"
        self.wait_for(question)
        requests = list(self.server.requests)
        self.assertEqual(self.command("button", "400", "NOTPROTON_MTLD3D_CHECK", "0").wait(5), 0)
        self.wait_for("front")
        self.game_ends()
        self.assertEqual(self.shown()[-2:], [question, "front"])
        self.assertEqual(self.server.requests, requests)
        self.close.touch()
        self.assertEqual(first.wait(10), 0)
        self.alive = alive
        self.settle()
        self.assert_works(OLD, row=NEW)

    def test_a_removed_plugin_stays_removed(self):
        (self.root / "plugins/mtld3d.conf").unlink()
        self.game_ends()
        self.assertFalse((self.root / "plugins/mtld3d.conf").exists())

    # What the network can answer.

    def test_a_version_that_is_none_is_refused(self):
        tags = ("", "latest", "v1.10", "1.10.0", "v1.10.0-rc1", "v1.10.0/../../../x", "../v1.10.0")
        tags += ("v1.10.0\nv1.10.0", "v1.10.0\n[NOTPROTON_X]", "$(touch x)", "v1.010.0", "v1.10.999999", None, 7, {})
        for tag in tags:
            with self.subTest(tag=tag):
                self.offer(tag, self.new)
                self.assertEqual(self.button("Install"), [f"Could not check for a new mtld3d. {OLD} stays installed."])
                self.assert_works(OLD)

    def test_an_answer_that_names_no_archive_is_refused(self):
        digest = hashlib.sha256(self.new).hexdigest()
        changes = [{"name": "x"}, {"digest": None}, {"digest": digest}, {"digest": f"sha256:{digest[1:]}"}]
        changes += [{"digest": "sha256:"}, {"digest": f"sha256:{digest[:-1]}\n"}, {"digest": "md5:" + digest}]
        for change in changes:
            with self.subTest(change=change):
                self.offer(NEW, self.new, **change)
                self.assertIn("Could not check", self.button("Install")[0])
                self.assert_works(OLD)
        for body in (b"", b"<html>", b"[]", b'{"tag_name": "v1.10.0", "assets": 9999999999}'):
            with self.subTest(body=body):
                self.server.release = body
                self.assertIn("Could not check", self.button("Install")[0])
                self.assert_works(OLD)

    def test_a_noted_release_is_checked_again_before_it_is_shown(self):
        self.offer(OLD, self.old)
        for text in ("v9.9.9\n[NOTPROTON_X]\n", "../x", "v1.0.0"):
            (self.base / ".available").write_text(text)
            self.server.mode = "api-fails"
            self.button()
            self.assert_works(OLD)

    def test_a_failed_download_changes_nothing(self):
        for mode in ("archive-fails", "truncated"):
            with self.subTest(mode=mode):
                self.server.mode = mode
                self.assert_refused()

    def test_an_archive_with_another_digest_changes_nothing(self):
        # A whole plugin of the right version, so nothing else refuses it.
        self.server.archive = rewrite(self.new, lambda members: members)
        self.assertNotEqual(self.server.archive, self.new)
        self.assert_refused()

    def test_what_an_archive_holds_beside_its_version_is_left_out(self):
        script = (self.base / "current/update.sh").read_text()
        extras = {
            "a file beside the folders": entry("CHANGES.txt"),
            "a name with a space": entry("Read me.txt"),
            "a folder beside the plugin's": entry("docs", kind=tarfile.DIRTYPE),
            "a file beside the plugin's": entry("plugins/other.conf"),
            "a symlink": entry("Applications", kind=tarfile.SYMTYPE, link="/Applications"),
            "another version": entry(f"mtld3d/{OLD}/update.sh"),
            "another current": entry("mtld3d/current", kind=tarfile.SYMTYPE, link="/tmp"),
            "a name that ends in the folder": entry(f"plugins/evil mtld3d/{NEW}/b"),
        }
        for what, extra in extras.items():
            for place in (0, None):
                with self.subTest(what=what, first=place == 0):
                    self.unpack(self.old)
                    self.offer(NEW, rewrite(self.new, lambda m: [extra, *m] if place == 0 else [*m, extra]))
                    self.assertIn("is installed", self.button("Install")[-1])
                    self.assert_works(NEW)
                    self.assertEqual((self.base / OLD / "update.sh").read_text(), script)
                    left = {path.name for path in self.base.iterdir() if path.name[0] != "."}
                    self.assertEqual(left, {OLD, NEW, "current"})

    def test_an_archive_with_a_bad_entry_changes_nothing(self):
        folder = f"mtld3d/{NEW}"
        extras = {
            "a path out of the folder": entry(f"{folder}/../../../evil"),
            "an absolute path": entry("/tmp/mtld3d-notproton-evil"),
            "a parent path": entry("../evil"),
            "the folder under another spelling": entry(f"./mtld3d/{NEW}/evil"),
            "the folder as a symlink": entry(f"mtld3d/{NEW}", kind=tarfile.SYMTYPE, link="/tmp"),
            "a file in the state of the script": entry("mtld3d/.available"),
            "a hidden file": entry(f"{folder}/.hidden"),
            "a symlink": entry(f"{folder}/link", kind=tarfile.SYMTYPE, link="/etc"),
            "a hard link": entry(f"{folder}/hard", kind=tarfile.LNKTYPE, link=f"{folder}/update.sh"),
            "a FIFO": entry(f"{folder}/fifo", kind=tarfile.FIFOTYPE),
            "a name with a space": entry(f"{folder}/a b"),
            "a name with a line break": entry(f"{folder}/a\nb"),
        }
        # A blank owner takes a column out of the listing.
        for what, name, kind, link in (
            ("a name with a space, blank owner", f"{folder}/a {folder}/b", tarfile.REGTYPE, ""),
            ("a symlink, blank owner", f"{folder}/a mtld3d/current", tarfile.SYMTYPE, NEW),
        ):
            extras[what] = entry(name, kind=kind, link=link)
            extras[what][0].uname = " "
        for what, extra in extras.items():
            for place in (0, None):
                with self.subTest(what=what, first=place == 0):
                    self.offer(NEW, rewrite(self.new, lambda m: [extra, *m] if place == 0 else [*m, extra]))
                    self.assert_refused()
        self.assertFalse(Path("/tmp/mtld3d-notproton-evil").exists())

    def test_a_release_can_have_other_files(self):
        def edit(members):
            for member, data in members:
                if member.name == f"mtld3d/{NEW}/stage32/d3d8.dll":
                    member.name = f"mtld3d/{NEW}/stage32/d3d10.dll"
                if member.name != f"mtld3d/{NEW}/window.js":
                    yield member, data

        self.offer(NEW, rewrite(self.new, edit))
        self.assertIn("is installed", self.button("Install")[-1])
        self.assertEqual(os.readlink(self.base / "current"), NEW)
        self.assertTrue((self.base / "current/stage32/d3d10.dll").is_file())

    def test_an_archive_that_lacks_a_file_changes_nothing(self):
        def without(name):
            return lambda members: [m for m in members if m[0].name != f"mtld3d/{NEW}/{name}"]

        def emptied(name):
            def edit(members):
                for member, data in members:
                    if member.name == f"mtld3d/{NEW}/{name}":
                        member.size, data = 0, b""
                    yield member, data

            return edit

        for name in ("plugin.conf", "update.sh", "variant.conf"):
            for edit in (without, emptied):
                with self.subTest(name=name, edit=edit.__name__):
                    self.offer(NEW, rewrite(self.new, edit(name)))
                    self.assert_refused()

    def test_an_archive_over_the_size_limits_changes_nothing(self):
        pristine = (self.base / "current/update.sh").read_text()
        for name in ("ARCHIVE_MAX_BYTES", "UNPACKED_MAX_BYTES"):
            with self.subTest(limit=name):
                limited, count = re.subn(rf"(?m)^{name}=.*$", f"{name}=1000", pristine)
                self.assertEqual(count, 1)
                (self.base / "current/update.sh").write_text(limited)
                self.assert_refused()

    def test_garbage_with_the_right_digest_changes_nothing(self):
        for archive in (b"", b"garbage", self.new[: len(self.new) // 2]):
            self.offer(NEW, archive)
            self.assert_refused()

    # Interruptions.

    def test_a_run_that_ends_early_leaves_no_process_and_the_installed_version(self):
        question = f"ask mtld3d {NEW} is available. You have {OLD}. Install it now?"
        # Only the script gets the signal; None closes the window instead.
        for sign in (signal.SIGKILL, signal.SIGTERM, None):
            for line, answer in ((question, "wait"), (f"busy Downloading mtld3d {NEW}…", "Install")):
                with self.subTest(sign=sign, line=line):
                    self.server.mode = "archive-hangs"
                    self.server.reached.clear()
                    run = self.click(answer)
                    self.wait_for(line)
                    if answer == "Install":
                        self.assertTrue(self.server.reached.wait(20))
                    if sign:
                        run.send_signal(sign)
                    else:
                        self.close.touch()
                    run.wait(10)
                    ended = time.monotonic()
                    self.settle()
                    self.assertLess(time.monotonic() - ended, 5)
                    self.assertEqual(self.shown()[-1], line)
                    self.server.mode = ""
                    self.offer(OLD, self.old)
                    self.button()
                    self.assert_works(OLD)
                    self.offer(NEW, self.new)
        self.button("Install")
        self.assert_works(NEW)

    def test_a_window_closed_before_the_last_step_stops_the_install(self):
        self.patch(lambda text: text.replace("/bin/sync\n", 'touch "$HOME/close"; wait "$window"\n'))
        self.click("Install").wait(20)
        self.settle()
        self.assert_works(OLD, row=NEW)

    def test_an_install_killed_at_any_step_leaves_a_whole_version(self):
        steps = {
            'tar -xf "$archive"': OLD,
            'rm -rf "${BASE:?}/$latest"': OLD,
            'mv "$work/new/mtld3d/$latest"': OLD,
            'ln -s "$latest"': OLD,
            "/bin/sync": OLD,
            'mv -fh "$work/current"': OLD,
            "installed=$latest": NEW,
            'replace "$work/variant.conf"': NEW,
            'replace "$work/plugin.conf"': NEW,
        }
        pristine = (self.base / "current/update.sh").read_text()
        for step, version in steps.items():
            with self.subTest(step=step):
                # The kill goes in front of the step, once the install is on.
                self.assertEqual(pristine.count(step), 1, step)
                killer = '{ [ -z "$archive" ] || kill -9 $$; } && ' + step
                (self.base / "current/update.sh").write_text(pristine.replace(step, killer))
                self.assertEqual(self.click("Install").wait(60), -signal.SIGKILL)
                self.settle()
                self.assertEqual(os.readlink(self.base / "current"), version)
                for name, source in BINARIES.items():
                    text = (self.base / "current" / name).read_text()
                    self.assertTrue(text.startswith(f"{source} of {version}\n"), name)
                # The next run completes the .conf files, whatever it finds.
                self.patch(lambda text: text)
                if version == OLD:
                    (self.base / "current/update.sh").write_text(pristine)
                self.offer(version, self.new)
                self.button()
                self.assert_works(version)
                self.offer(NEW, self.new)
                self.button("Install")
                self.assert_works(NEW)
                self.unpack(self.old)
                self.assert_works(OLD)


class ArchiveTest(unittest.TestCase):
    """The archive itself: one a test packed, and the one NOTPROTON_ARCHIVE names."""

    def test_the_archive_holds_the_plugin_and_nothing_else(self):
        with tempfile.TemporaryDirectory(prefix="mtld3d-notproton-pack-") as directory:
            started = int(time.time())
            self.check(pack(Path(directory), "v1.2.3-4-g119c0db"), started)
        if "NOTPROTON_ARCHIVE" in os.environ:
            self.check(Path(os.environ["NOTPROTON_ARCHIVE"]).read_bytes(), 0)

    def check(self, archive, started):
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            members = {member.name: member for member in tar}
            order = list(members)
            version = members["mtld3d/current"].linkname
            folder = f"mtld3d/{version}"
            files = {name for name, member in members.items() if member.isfile()}
            expected = {f"{folder}/{name}" for name in (*BINARIES, *TEXTS)}
            confs = ["variants/mtld3d.conf", "plugins/mtld3d.conf"]
            self.assertEqual(files, expected | {"INSTALL.txt"} | set(confs))
            self.assertEqual(order[-3:], ["mtld3d/current", *confs], "the order installs")
            for name, member in members.items():
                self.assertTrue(member.isfile() or member.isdir() or name == "mtld3d/current", name)
                if member.isfile():
                    executable = name.removeprefix(f"{folder}/") in EXECUTABLES
                    self.assertEqual(member.mode, 0o755 if executable else 0o644, name)
                    self.assertGreaterEqual(member.mtime, started, name)
                    self.assertGreater(member.size, 0, name)
            text = {name: tar.extractfile(name).read() for name in files}
        commands = re.search(r"(?ms)^NP=.*?\n\n", text["INSTALL.txt"].decode()).group(0).strip()
        self.assertIn(f"```sh\n{commands}\n```", (SCRIPTS.parent / "INSTALL.md").read_text())
        self.assertEqual(text[confs[0]], text[f"{folder}/variant.conf"])
        self.assertEqual(text[confs[1]], text[f"{folder}/plugin.conf"])
        self.assertNotIn(b"@VERSION@", text[confs[1]])
        self.assertEqual(text[confs[1]].count(b"\n#@UPDATE@\n[NOTPROTON_MTLD3D_CHECK]\n"), 1)
        found = rows(text[confs[1]].decode())
        main = dict(found["NOTPROTON_MTLD3D"])
        self.assertEqual(main["label"], "Enable mtld3d")
        self.assertNotIn("group", main)
        about = dict(found["NOTPROTON_MTLD3D_ABOUT"])
        self.assertEqual((about["type"], about["open"]), ("button", "https://github.com/athei/mtld3d"))
        # NotProton names the plugin after its first row.
        self.assertEqual((next(iter(found)), main["name"]), ("NOTPROTON_MTLD3D", "mtld3d"))
        parents = {
            "NOTPROTON_MTLD3D": "NOTPROTON_MTLD3D_ABOUT",
            "NOTPROTON_MTLD3D_CHECK": None,
            "NOTPROTON_MTLD3D_ABOUT": None,
        }
        for name, fields in found.items():
            parent = parents.get(name, "NOTPROTON_MTLD3D")
            self.assertEqual(dict(fields).get("depends"), parent, name)
            if parent is None:
                # Without the tools it shows where mtld3d does not.
                self.assertEqual(dict(fields)["tools"], main["tools"], name)
        for hdr in (False, True):
            for vivid in (False, True):
                on = ["NOTPROTON_MTLD3D"] + hdr * ["NOTPROTON_MTLD3D_HDR"] + vivid * ["NOTPROTON_MTLD3D_VIVID_COLOR"]
                expected = {
                    "MTLD3D_CONFIG_COLOR_HDR_ENABLE": "true" if hdr else "false",
                    "MTLD3D_CONFIG_COLOR_SPACE": "passthrough" if vivid else "accurate",
                }
                self.assertEqual(environment(found, *on), expected)
        for name, fields in found.items():
            self.assertLessEqual(len(dict(fields).get("group", "")), 64, name)
        for name, fields in found.items():
            if "type" not in dict(fields):
                self.assertIn("env", dict(fields), name)
                self.assertFalse(name.startswith("NOTPROTON_ENV_"), name)
                # NotProton's list for all games leaves out a switch whose `on` is its `off`.
                listed = dict(fields).get("on", "1") != dict(fields).get("off", "0")
                self.assertEqual(listed, name == "NOTPROTON_MTLD3D", name)
        cursor = environment(found, "NOTPROTON_MTLD3D", "NOTPROTON_MTLD3D_SOFTWARE_CURSOR")
        self.assertEqual(cursor["MTLD3D_CONFIG_CURSOR_SOFTWARE"], "true")
        for name, fields in found.items():
            # NotProton puts a "Default" entry in front of a dropdown's own.
            self.assertNotIn(("type", "choice"), fields, name)
            self.assertNotIn(version, dict(fields)["description"], name)
        with tempfile.TemporaryDirectory(prefix="mtld3d-notproton-js-") as directory:
            script = Path(directory) / "window.js"
            script.write_bytes(text[f"{folder}/window.js"])
            compiled = Path(directory) / "window.scpt"
            subprocess.run(["osacompile", "-l", "JavaScript", "-o", compiled, script], check=True)


@unittest.skipUnless("NOTPROTON_ARCHIVE" in os.environ, "NOTPROTON_ARCHIVE names no archive")
class ReleaseTest(PluginTest):
    """The update to the archive NOTPROTON_ARCHIVE names, as a user will get it."""

    def test_the_button_installs_after_a_confirmation(self):
        archive = Path(os.environ["NOTPROTON_ARCHIVE"]).read_bytes()
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            version = tar.getmember("mtld3d/current").linkname
        if not re.fullmatch(r"v\d+\.\d+\.\d+", version):
            self.skipTest(f"{version} is no release, which no update installs")
        (self.base / OLD).rename(self.base / "v0.0.1")
        (self.base / "current").unlink()
        (self.base / "current").symlink_to("v0.0.1")
        self.offer(version, archive)
        self.assertEqual(len(self.button("Install")), 2)
        self.assertEqual(os.readlink(self.base / "current"), version)
        self.assertEqual(self.other_files(), self.others)


def load_tests(loader, _tests, _pattern):
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(PluginTest))
    suite.addTests(loader.loadTestsFromTestCase(ArchiveTest))
    suite.addTest(ReleaseTest("test_the_button_installs_after_a_confirmation"))
    return suite


if __name__ == "__main__":
    sys.exit(not unittest.main(exit=False).result.wasSuccessful())
