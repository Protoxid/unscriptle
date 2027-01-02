"""Studio starts and stops a character: it always saves before it ends, also when Studio itself is gone, and never runs twice."""
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from agent import daemon, shutdown
from agent.storage import file_lock
from studio import running
from studio.running import Running
from studio.store import Refused, Store

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Plays the character: says it started, lives until its line to Studio closes, saves, ends.
STAND_IN = '''import os, pathlib, sys, time
print("[Vault] something first", flush=True)
print("[Daemon] Started. Backup to the state branch: off.", flush=True)
while os.read(0, 1): pass
time.sleep(0.3)
pathlib.Path(sys.argv[1]).write_text("saved")
print("[Daemon] Stopped; everything is saved.", flush=True)
'''
REFUSES = '''print("[Daemon] Not started: data/vault.enc could not be decrypted.", flush=True); raise SystemExit(78)'''
BREAKS = '''print("[Daemon] Started.", flush=True); raise SystemExit(3)'''


def until(true, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if true():
            return True
        time.sleep(0.03)
    return False


class WithRunning(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        self.store = Store(self.root / "persona", self.root / ".env", self.root / "data", "noa")
        self.store.data.mkdir()
        self.saved = self.root / "saved"
        ready = patch.object(Store, "ready", return_value=[{"id": "x", "needed": True, "done": True, "label": "X"}])
        ready.start()
        self.addCleanup(ready.stop)
        self.running = self.plays(STAND_IN)

    def plays(self, script):
        it = Running(command=lambda store: [sys.executable, "-c", script, str(self.saved)])
        self.addCleanup(it.stop_all)
        return it

    def now(self):
        return self.running.state(self.store)["now"]


class TestRunning(WithRunning):
    def test_it_starts_and_a_stop_lets_it_save_first(self):
        self.assertEqual(self.now(), "off")
        self.running.start(self.store)
        self.assertIn(self.now(), ("starting", "on"))
        self.assertTrue(until(lambda: self.now() == "on"))
        self.running.stop(self.store)
        self.assertEqual(self.now(), "stopping")
        self.assertTrue(until(lambda: self.now() == "off"))
        self.assertTrue(self.saved.exists())
        self.assertEqual(self.running.state(self.store)["said"], "")
        self.running.start(self.store)  # and it can start again
        self.assertTrue(until(lambda: self.now() == "on"))

    def test_two_never_run_at_once(self):
        self.running.start(self.store)
        with self.assertRaises(Refused):
            self.running.start(self.store)

    def test_one_started_in_another_window_is_seen_and_left_alone(self):
        held, done = threading.Event(), threading.Event()

        def another():
            with file_lock(self.store.data / "runtime"):
                held.set()
                done.wait(20)
        other = threading.Thread(target=another)
        other.start()
        try:
            held.wait(5)
            self.assertEqual(self.now(), "elsewhere")
            for attempt in (self.running.start, self.running.stop):
                with self.assertRaises(Refused):
                    attempt(self.store)
        finally:
            done.set()
            other.join()
        self.assertEqual(self.now(), "off")

    def test_one_that_moved_to_a_server_does_not_start_here(self):
        (self.store.data / daemon.MOVED).write_text("")
        self.assertEqual(self.now(), "moved")
        with self.assertRaises(Refused):
            self.running.start(self.store)

    def test_an_unfinished_character_does_not_start(self):
        with (
            patch.object(Store, "ready", return_value=[{"id": "openrouter", "needed": True, "done": False, "label": "OpenRouter key"}]),
            self.assertRaisesRegex(Refused, "OpenRouter key"),
        ):
            self.running.start(self.store)

    def test_why_it_did_not_start_or_ended_is_told(self):
        for script, says in ((REFUSES, "data/vault.enc could not be decrypted"), (BREAKS, "3")):
            self.running = self.plays(script)
            self.running.start(self.store)
            self.assertTrue(until(lambda: self.now() == "off"))
            self.assertIn(says, self.running.state(self.store)["said"])

    def test_closing_studio_waits_until_everyone_saved(self):
        self.running.start(self.store)
        self.assertTrue(until(lambda: self.now() == "on"))
        self.assertEqual(self.running.names(), ["noa"])
        self.running.stop_all()
        self.assertTrue(self.saved.exists())

    def test_it_still_saves_when_studio_is_gone_without_a_word(self):
        code = f'''import os, pathlib, sys, time
from studio.running import Running
from studio.store import Store
Store.ready = lambda *a: []
root = pathlib.Path({str(self.root)!r})
it = Running(command=lambda store: [sys.executable, "-c", {STAND_IN!r}, {str(self.saved)!r}])
store = Store(root / "persona", root / ".env", root / "data", "noa")
it.start(store)
while it.state(store)["now"] != "on": time.sleep(0.03)
os._exit(1)
'''
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, timeout=30)
        self.assertTrue(until(self.saved.exists))


class TestCommand(WithRunning):
    def test_it_is_the_ordinary_live_command_for_this_character(self):
        self.assertEqual(running.command(self.store)[-3:], ["--persona", "noa", "--daemon"])
        loose = Store(self.root / "persona", self.root / ".env", self.root / "data")
        self.assertNotIn("--persona", running.command(loose))
        self.assertTrue(pathlib.Path(running.command(loose)[-2]).is_file())

    def test_studios_own_offline_mode_does_not_reach_it(self):
        with patch.dict(os.environ, {"PERSONA_MODE": "offline", "PERSONA_HOME": "x"}):
            there = running.surroundings(self.store)
        self.assertNotIn("PERSONA_MODE", there)
        self.assertNotIn("PERSONA_HOME", there)
        self.assertEqual(there[daemon.ENDS_WITH_STUDIO], "1")


class TestDaemonsEnd(unittest.TestCase):
    def setUp(self):
        shutdown.reset()
        self.addCleanup(shutdown.reset)

    def test_it_stops_when_its_line_to_studio_closes(self):
        mine, studios = os.pipe()
        self.addCleanup(os.close, mine)
        with patch.dict(os.environ, {daemon.ENDS_WITH_STUDIO: "1"}), daemon.stop_signals(), daemon.stop_with_studio(mine):
            time.sleep(0.1)
            self.assertFalse(shutdown.requested())
            os.close(studios)
            self.assertTrue(until(shutdown.requested, 5))

    def test_started_by_hand_it_does_not_listen_for_studio(self):
        mine, studios = os.pipe()
        self.addCleanup(os.close, mine)
        with patch.dict(os.environ, {daemon.ENDS_WITH_STUDIO: ""}), daemon.stop_signals(), daemon.stop_with_studio(mine):
            os.close(studios)
            time.sleep(0.3)
            self.assertFalse(shutdown.requested())


class TestDoubleClick(unittest.TestCase):
    def test_windows_can_read_the_start_file(self):
        raw = (ROOT / "start-studio.bat").read_bytes()
        self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"))  # with other line ends cmd can lose its place
        raw.decode("ascii")
        text = raw.decode("ascii")
        for part in ('cd /d "%~dp0"', "requirements.txt", "studio.py", "3, 11"):
            self.assertIn(part, text)
        self.assertNotIn("--daemon", text)  # opening Studio never starts anybody
        self.assertIn("*.bat text eol=crlf", (ROOT / ".gitattributes").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
