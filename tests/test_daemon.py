"""The always-on mode: when she is woken, how he is answered, how it stops, and that it never runs next to another copy."""
import contextlib
import datetime as dt
import io
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
from unittest.mock import Mock, patch

from agent import daemon, git_checkpoint, shutdown
from agent.config import config
from agent.git_checkpoint import CheckpointError
from agent.notifier import OperatorNotifier
from agent.runtime import execution_mode
from agent.storage import LockBusy, file_lock

START = dt.datetime(2026, 12, 20, 3, 0, tzinfo=dt.timezone.utc)
MINUTE = 60


class World(unittest.TestCase):
    """The daemon on a fake clock, with ticks, Telegram and git replaced."""

    def setUp(self):
        shutdown.reset()
        self.addCleanup(shutdown.reset)
        self.seconds, self.ticks, self.polls, self.waiting = 0.0, [], [], []
        self.next_check = None       # minutes from START
        self.on_tick = lambda kind: 0
        self.updates = lambda: "quiet"
        self.last_update_id = 1
        self.notifier = Mock(bot_token="")
        self.notifier.waiting_messages.side_effect = lambda: list(self.waiting)
        self.notifier.wait_for_updates.side_effect = self.poll
        self.notifier.get_operator_messages.side_effect = self.fetch
        self.state = Mock()
        self.state.load.side_effect = lambda: {"phone": {"next_check_at": self.next_check and self.at(self.next_check).isoformat()}}
        self.vault = Mock(_load_failed=False)
        self.published, self.moved = [], False
        for target, value in (("agent.daemon.notifier", self.notifier), ("agent.daemon.run_tick", self.tick),
                              ("agent.daemon.mind_store", lambda: self.state), ("agent.daemon.vault", self.vault),
                              ("agent.daemon.memory_store", Mock(get_telegram_last_update_id=lambda: self.last_update_id)),
                              ("agent.daemon.publish_state", lambda root: self.published.append(self.minute)),
                              ("agent.daemon.state_moved", lambda root: self.moved),
                              ("agent.daemon.prune_old_states", Mock())):
            self.use(patch(target, value))
        self.use(patch.object(config, "telegram_bot_token", "test-token"))
        self.use(patch.object(config, "enable_wakeups", True))
        self.out = io.StringIO()

    def use(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    @staticmethod
    def at(minutes):
        return START + dt.timedelta(minutes=minutes)

    @property
    def minute(self):
        return round(self.seconds / MINUTE, 1)

    def pass_time(self, seconds):
        self.seconds += seconds
        if self.seconds >= self.until * MINUTE:
            shutdown.request()

    def poll(self, seconds):
        self.polls.append(self.minute)
        answer = self.updates()
        self.pass_time(seconds if answer == "quiet" else 0.1)
        return answer

    def fetch(self, dry_run=None):
        self.last_update_id += 1

    def tick(self, dry_run=None, telegram_only=False):
        self.assertIs(dry_run, False)
        kind = "answer" if telegram_only else "look"
        self.ticks.append((kind, self.minute))
        self.pass_time(1)
        return self.on_tick(kind)

    def run_for(self, minutes, **kwargs):
        self.until = minutes
        runner = daemon.Daemon(pathlib.Path("nowhere"), clock=lambda: self.seconds, now=lambda: START + dt.timedelta(seconds=self.seconds),
                               sleep=self.pass_time, **kwargs)
        with contextlib.redirect_stdout(self.out):
            self.result = runner.run()
        return [m for kind, m in self.ticks if kind == "look"]

    def assertTimes(self, found, expected):
        self.assertEqual(len(found), len(expected), found)
        for a, b in zip(found, expected):
            self.assertAlmostEqual(a, b, delta=0.6)


class TestWhenSheIsWoken(World):
    def test_looks_at_start_and_then_every_half_hour_while_her_phone_is_away(self):
        self.next_check = 600
        self.assertTimes(self.run_for(95), [0, 30, 60, 90])

    def test_a_run_knows_that_it_is_part_of_the_always_on_process(self):
        from agent import runtime
        seen = []
        self.on_tick = lambda kind: seen.append(runtime.always_on) or 0
        self.run_for(5)
        self.assertEqual((seen, runtime.always_on), ([True], False))

    def test_tick_resets_per_run_client_and_state_caches(self):
        from agent.bsky_client import bsky_client
        from agent.state_manager import state_manager
        bsky_client._saved_feed_uris = ["at://old"]
        bsky_client.held_back = "name"
        state_manager._state = object()
        seen = []

        def inspect(kind):
            seen.append((bsky_client._saved_feed_uris, bsky_client.held_back, state_manager._state))
            return 0

        self.on_tick = inspect
        self.run_for(5)
        self.assertEqual(seen, [(None, "", None)])

    def test_her_own_time_comes_first(self):
        self.next_check = 17
        self.on_tick = lambda kind: setattr(self, "next_check", self.next_check if self.minute < 17 else 600) or 0
        self.assertTimes(self.run_for(50), [0, 17, 47])

    def test_a_time_in_the_past_never_becomes_a_busy_loop(self):
        self.next_check = -60
        self.assertTimes(self.run_for(65), [0, 30, 60])

    def test_a_chat_does_not_add_decisions(self):
        self.next_check = 600
        sent = iter(["message"])
        self.updates = lambda: next(sent, "quiet") if self.seconds > 5 * MINUTE else "quiet"
        self.notifier.get_operator_messages.side_effect = lambda dry_run=None: (self.fetch(), self.waiting.append("7"))

        def answered(kind):
            if kind == "answer":
                self.waiting.clear()
                self.next_check = self.seconds / MINUTE  # what wake() does after a chat
            elif self.minute > 1:
                self.next_check = 600
            return 0
        self.on_tick = answered
        self.assertTimes(self.run_for(45), [0, 30])
        self.assertEqual([k for k, _ in self.ticks], ["look", "answer", "look"])

    def test_while_paused_only_the_half_hourly_upkeep_runs(self):
        self.next_check = 10
        with patch.object(config, "enable_wakeups", False):
            self.assertTimes(self.run_for(35), [0, 30])

    def test_failing_runs_wait_longer_each_time_and_alert_him(self):
        self.next_check = -60
        self.on_tick = lambda kind: 1
        self.assertTimes(self.run_for(70), [0, 5, 15, 35, 65])
        self.notifier.operational_alert.assert_called_with("daemon_failing")

    def test_an_error_does_not_end_it_and_is_not_printed(self):
        def broken(kind):
            raise ValueError("SECRET TEXT")
        self.on_tick = broken
        self.assertEqual(len(self.run_for(6)), 2)
        self.assertIn("ValueError", self.out.getvalue())
        self.assertNotIn("SECRET", self.out.getvalue())

    def test_everything_is_saved_before_a_run_reloads_the_vault(self):
        order = []
        self.vault.save_vault.side_effect = lambda: order.append("save")
        self.on_tick = lambda kind: order.append("run") or 0
        self.run_for(1)
        self.assertEqual(order[:2], ["save", "run"])

    def test_after_a_failed_load_nothing_is_saved_over_the_vault(self):
        self.vault._load_failed = True
        self.run_for(1)
        self.vault.save_vault.assert_not_called()


class TestAnsweringHim(World):
    def setUp(self):
        super().setUp()
        self.next_check = 6000

    def message_at(self, minute):
        sent = iter(["message"])
        self.updates = lambda: next(sent, "quiet") if self.seconds >= minute * MINUTE else "quiet"
        self.notifier.get_operator_messages.side_effect = lambda dry_run=None: (self.fetch(), self.waiting.append("7"))

    def answers(self):
        return [m for kind, m in self.ticks if kind == "answer"]

    def test_he_is_answered_right_away(self):
        self.message_at(3)
        self.on_tick = lambda kind: self.waiting.clear() or 0
        self.run_for(10)
        self.assertTimes(self.answers(), [3.1])

    def test_an_answer_that_cannot_be_written_is_retried_with_growing_pauses(self):
        self.message_at(3)
        self.run_for(20)
        self.assertTimes(self.answers(), [3.1, 4.1, 6.1, 10.1, 18.1])

    def test_a_new_message_is_tried_at_once(self):
        self.waiting = ["1"]
        sent = iter(["message"])
        self.updates = lambda: next(sent, "quiet") if self.seconds >= 11 * MINUTE else "quiet"
        self.notifier.get_operator_messages.side_effect = lambda dry_run=None: (self.fetch(), self.waiting.append("2"))
        self.run_for(12)
        self.assertTrue(any(11 <= m <= 11.6 for m in self.answers()), self.answers())

    def test_many_waiting_messages_continue_without_a_pause(self):
        self.waiting = ["1", "2", "3", "4", "5"]
        self.on_tick = lambda kind: (self.waiting.__delitem__(slice(0, 3)) if kind == "answer" else None) or 0
        self.run_for(1)
        self.assertEqual(len(self.answers()), 2)

    def test_messages_of_strangers_start_no_run(self):
        sent = iter(["message"] * 3)
        self.updates = lambda: next(sent, "quiet")
        self.run_for(5)
        self.assertEqual(self.answers(), [])

    def test_a_fetch_that_gets_nowhere_is_not_repeated_in_a_busy_loop(self):
        self.updates = lambda: "message"
        self.notifier.get_operator_messages.side_effect = lambda dry_run=None: None
        self.run_for(5)
        self.assertLess(len(self.polls), 12)

    def test_an_unreachable_telegram_is_asked_less_and_less_often(self):
        self.updates = lambda: "failed"
        looks = self.run_for(60)
        self.assertLess(len(self.polls), 25)
        self.assertEqual(len(looks), 2)

    def test_another_program_reading_the_bot_is_reported(self):
        self.updates = lambda: "conflict"
        self.run_for(10)
        self.notifier.operational_alert.assert_called_with("telegram_other_reader")

    def test_without_telegram_she_still_lives(self):
        with patch.object(config, "telegram_bot_token", ""):
            self.assertEqual(len(self.run_for(35)), 2)
        self.assertEqual(self.polls, [])


class TestStateBranch(World):
    def setUp(self):
        super().setUp()
        self.next_check = 6000

    def test_nothing_is_pushed_unless_asked(self):
        self.run_for(200)
        self.assertEqual(self.published, [])

    def test_backup_runs_at_its_interval_and_once_more_when_stopping(self):
        self.run_for(100, backup_minutes=45)
        self.assertTimes(self.published, [45, 90, 100])

    def test_a_failed_backup_never_stops_her(self):
        with patch("agent.daemon.publish_state", side_effect=CheckpointError("network")):
            self.assertEqual(len(self.run_for(65, backup_minutes=10)), 3)
        self.assertEqual(self.result, 0)
        self.notifier.operational_alert.assert_called_with("backup_failing")

    def test_it_stops_when_another_copy_changed_the_state(self):
        self.on_tick = lambda kind: setattr(self, "moved", True) or 0
        self.run_for(500, backup_minutes=20)
        self.assertEqual(self.result, daemon.DO_NOT_RESTART)
        self.assertEqual(self.published, [])
        self.notifier.operational_alert.assert_called_with("state_conflict")
        self.assertLess(self.minute, 25)

    def test_the_check_runs_hourly_even_without_backup(self):
        self.on_tick = lambda kind: setattr(self, "moved", True) or 0
        self.run_for(500)
        self.assertEqual(self.result, daemon.DO_NOT_RESTART)
        self.assertLess(self.minute, 65)

    def test_a_refused_checkpoint_during_a_run_stops_it_too(self):
        def refused(kind):
            raise CheckpointError("remote_changed")
        self.on_tick = refused
        self.run_for(500)
        self.assertEqual((self.result, len(self.ticks)), (daemon.DO_NOT_RESTART, 1))


class TestStopping(World):
    def test_a_stop_while_waiting_ends_it_at_once(self):
        def wait(seconds):
            signal.raise_signal(signal.SIGTERM)
            self.fail("kept waiting")
        self.notifier.wait_for_updates.side_effect = wait
        with daemon.stop_signals():
            self.run_for(60)
        self.assertEqual((self.result, len(self.ticks)), (0, 1))

    def test_a_stop_during_a_run_lets_it_finish_and_saves(self):
        finished = []

        def run(kind):
            signal.raise_signal(signal.SIGTERM)
            finished.append(self.vault.save_vault.call_count)
            return 0
        self.on_tick = run
        with daemon.stop_signals():
            self.run_for(60)
        self.assertEqual((self.result, len(finished)), (0, 1))
        self.assertGreater(self.vault.save_vault.call_count, finished[0])

    def test_signal_handlers_are_put_back(self):
        before = signal.getsignal(signal.SIGTERM)
        with daemon.stop_signals():
            self.assertIsNot(signal.getsignal(signal.SIGTERM), before)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)


class TestStart(unittest.TestCase):
    def setUp(self):
        shutdown.reset()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        (self.root / "vault.enc").write_bytes(b"x")
        self.vault = Mock(_load_failed=False, enc_file=self.root / "vault.enc")
        self.loop = Mock()
        self.loop.return_value.run.return_value = 0
        self.moved = Mock(return_value=False)
        for patcher in (patch("agent.daemon.vault", self.vault), patch("agent.daemon.Daemon", self.loop),
                        patch("agent.daemon.state_moved", self.moved), patch("agent.daemon.DATA_DIR", self.root),
                        patch.dict(os.environ, {"DATA_ENCRYPTION_KEY": "k"})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def start_it(self, mode="live"):
        self.out = io.StringIO()
        with execution_mode(mode), contextlib.redirect_stdout(self.out):
            return daemon.main()

    def refused(self, code=daemon.DO_NOT_RESTART, **kwargs):
        self.assertEqual(self.start_it(**kwargs), code)
        self.loop.assert_not_called()

    def test_starts_when_everything_is_in_place(self):
        self.assertEqual(self.start_it(), 0)
        self.assertEqual(self.loop.call_args.kwargs["backup_minutes"], 0)

    def test_backup_interval_comes_from_the_environment(self):
        for value, expected in (("60", 60), ("", 0), ("soon", 0), ("-5", 0), ("1", 10)):
            with patch.dict(os.environ, {"PERSONA_BACKUP_MINUTES": value}):
                self.start_it()
            self.assertEqual(self.loop.call_args.kwargs["backup_minutes"], expected, value)

    def test_never_starts_empty_or_with_an_unreadable_vault(self):
        self.vault.load_vault.return_value = False
        self.refused()
        (self.root / "vault.enc").unlink()
        self.refused()
        self.vault.save_vault.assert_not_called()

    def test_a_copy_left_behind_after_a_move_never_starts(self):
        (self.root / daemon.MOVED).write_text("")
        self.refused()
        self.assertIn("another computer", self.out.getvalue())
        self.vault.load_vault.assert_not_called()

    def test_needs_its_own_key_and_live_mode(self):
        self.refused(mode="offline")
        with patch.object(config, "dry_run", True):
            self.refused()
        with patch.object(config, "emergency_stop", True):
            self.refused()
        with patch.dict(os.environ, {"DATA_ENCRYPTION_KEY": "", "VAULT_KEY": ""}):
            self.refused()

    def test_refuses_an_outdated_state_and_retries_later_when_it_cannot_tell(self):
        self.moved.return_value = True
        self.refused()
        self.moved.return_value = None
        self.refused(code=1)
        self.moved.side_effect = CheckpointError("base_missing")
        self.refused()

    def test_only_one_copy_per_data_folder(self):
        taken, done = threading.Event(), threading.Event()

        def hold():
            with file_lock(self.root / "runtime"):
                taken.set()
                done.wait(10)
        thread = threading.Thread(target=hold)
        thread.start()
        try:
            taken.wait(10)
            self.refused(code=1)
        finally:
            done.set()
            thread.join()
        self.assertEqual(self.start_it(), 0)

    def test_a_lock_held_by_another_process_is_seen_without_waiting(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1])\nfrom agent.storage import file_lock\n"
                "with file_lock(sys.argv[2]):\n print('held', flush=True); sys.stdin.readline()")
        repo = str(pathlib.Path(daemon.__file__).resolve().parents[1])
        with subprocess.Popen([sys.executable, "-c", code, repo, str(self.root / "runtime")],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as other:
            self.assertEqual(other.stdout.readline().strip(), "held")
            with self.assertRaises(LockBusy):
                with file_lock(self.root / "runtime", wait=False):
                    self.fail("got a lock that is taken")
            other.communicate("\n")
        with file_lock(self.root / "runtime", wait=False):
            pass

    def test_cannot_be_combined_with_offline_or_preview(self):
        from agent import cli
        for flag in ("--dry-run", "--preview", "--status"):
            with patch.object(sys, "argv", ["agent_runner.py", "--daemon", flag]), self.assertRaises(SystemExit):
                cli.main()
        self.loop.assert_not_called()


class TestStopInsideARun(unittest.TestCase):
    def test_after_his_messages_a_stop_skips_her_wakeup_and_saves(self):
        from agent import tick
        self.addCleanup(shutdown.reset)
        shutdown.reset()
        with tempfile.TemporaryDirectory() as tmp, execution_mode("live"), contextlib.redirect_stdout(io.StringIO()), \
             patch("agent.vault.vault") as vault, \
             patch("agent.delivery.recover_delivery", return_value=True), \
             patch("agent.delivery.checkpoint") as checkpoint, patch("agent.state_manager.state_manager"), \
             patch("agent.mind_state.mind_store"), patch.object(tick, "image_engine"), patch.object(tick, "bsky_client"), \
             patch.object(tick, "notifier") as notifier, patch.object(tick, "_run_mind_tick") as wakeup:
            vault.vault_dir = pathlib.Path(tmp)
            notifier.process_operator_inbox.side_effect = lambda *a, **k: shutdown.request() or 1
            self.assertEqual(tick.run_tick(dry_run=False), 0)
        wakeup.assert_not_called()
        vault.save_vault.assert_called()
        checkpoint.assert_called()


class TestWaitForUpdates(unittest.TestCase):
    def ask(self, answer):
        notifier = OperatorNotifier()
        with execution_mode("live"), patch.object(config, "telegram_bot_token", "t"), \
             patch("agent.memory_store.memory_store.get_telegram_last_update_id", return_value=41), \
             patch("agent.memory_store.memory_store.set_telegram_last_update_id") as confirm, \
             patch("agent.telegram_transport.urllib.request.urlopen", side_effect=[answer]) as call:
            result = notifier.wait_for_updates(25)
        confirm.assert_not_called()
        self.url = call.call_args.args[0].full_url
        self.assertGreater(call.call_args.kwargs["timeout"], 25)
        return result

    @staticmethod
    def body(text):
        response = io.BytesIO(text)
        return contextlib.closing(response)

    def test_it_only_says_whether_something_is_there(self):
        self.assertEqual(self.ask(self.body(b'{"ok":true,"result":[]}')), "quiet")
        self.assertEqual(self.ask(self.body(b'{"ok":true,"result":[{"update_id":42}]}')), "message")
        self.assertIn("offset=42", self.url)
        self.assertIn("timeout=25", self.url)

    def test_problems_are_told_apart(self):
        self.assertEqual(self.ask(urllib.error.HTTPError("https://x/bottoken", 409, "", {}, None)), "conflict")
        self.assertEqual(self.ask(urllib.error.HTTPError("https://x/bottoken", 502, "", {}, None)), "failed")
        self.assertEqual(self.ask(TimeoutError()), "failed")


class TestStateMoved(unittest.TestCase):
    """Against a real local repository."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.remote, self.root = pathlib.Path(tmp.name) / "remote.git", pathlib.Path(tmp.name) / "work"
        self.git(None, "init", "-q", "--bare", str(self.remote))
        self.git(None, "init", "-q", str(self.root))
        self.git(self.root, "remote", "add", "origin", str(self.remote))
        self.git(self.root, "config", "user.name", "t")
        self.git(self.root, "config", "user.email", "t@example.invalid")
        (self.root / "data").mkdir()
        (self.root / "data" / "vault.enc").write_bytes(b"one")
        (self.root / "data" / ".state_base").write_text("")

    @staticmethod
    def git(cwd, *args):
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    def test_own_state_foreign_state_and_no_answer(self):
        self.assertIs(git_checkpoint.state_moved(self.root), False)
        git_checkpoint.publish_state(self.root)
        self.assertIs(git_checkpoint.state_moved(self.root), False)
        base = (self.root / "data" / ".state_base").read_text()
        (self.root / "data" / "vault.enc").write_bytes(b"two")
        git_checkpoint.publish_state(self.root)
        (self.root / "data" / ".state_base").write_text(base)
        self.assertIs(git_checkpoint.state_moved(self.root), True)
        self.git(self.root, "remote", "set-url", "origin", str(self.remote) + "-gone")
        self.assertIsNone(git_checkpoint.state_moved(self.root))
        (self.root / "data" / ".state_base").unlink()
        with self.assertRaises(CheckpointError):
            git_checkpoint.state_moved(self.root)

    def test_old_backup_copies_do_not_fill_the_disk_and_backups_go_on(self):
        copies = []
        for content in (b"one", b"two"):
            (self.root / "data" / "vault.enc").write_bytes(content)
            git_checkpoint.publish_state(self.root)
            copies.append(self.git(self.root, "hash-object", "data/vault.enc"))
        git_checkpoint.prune_old_states(self.root, older_than="now")
        kept = self.git(self.root, "cat-file", "--batch-all-objects", "--batch-check")
        self.assertNotIn(copies[0], kept)
        (self.root / "data" / "vault.enc").write_bytes(b"three")
        git_checkpoint.publish_state(self.root)
        self.assertEqual(self.git(self.remote, "show", "state:vault.enc"), "three")


class TestServerFiles(unittest.TestCase):
    ROOT = pathlib.Path(daemon.__file__).resolve().parents[1]

    def read(self, name):
        return (self.ROOT / "deploy" / name).read_text(encoding="utf-8")

    def test_service_runs_the_daemon_and_gives_it_time_to_finish(self):
        unit = self.read("systemd/persona.service")
        for line in ("agent_runner.py --daemon", "Environment=ENV=production", f"RestartPreventExitStatus={daemon.DO_NOT_RESTART}",
                     "Restart=on-failure", "KillMode=mixed", "TimeoutStopSec=900"):
            self.assertIn(line, unit)
        for secret in ("TOKEN=", "PASSWORD=", "KEY="):
            self.assertNotIn(secret, unit)

    def test_example_settings_hold_no_values_for_secrets_and_leave_the_backup_off(self):
        rows = dict(line.split("=", 1) for line in self.read(".env.example").splitlines() if "=" in line and not line.startswith("#"))
        for name in ("BSKY_HANDLE", "BSKY_APP_PASSWORD", "OPENROUTER_API_KEY", "DATA_ENCRYPTION_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
            self.assertEqual(rows[name], "", name)
        self.assertEqual(rows["PERSONA_BACKUP_MINUTES"], "0")
        self.assertNotIn("PERSONA_GIT_CHECKPOINT", rows)

    def test_the_guide_protects_the_keys_and_starts_her_last(self):
        guide = self.read("README_VPS.md")
        steps = ("adduser", "git clone", "pip install -r requirements.txt", "chmod 600 .env", "run_tests.py", "--status", "systemctl enable --now persona", "/health")
        places = [guide.index(step) for step in steps]
        self.assertEqual(places, sorted(places))

if __name__ == "__main__":
    unittest.main()
