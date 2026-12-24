"""The readable copy of the memory is there only while the program runs, and goes only when vault.enc holds all of it."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent import cli, daemon
from agent import vault as vault_module
from agent.runtime import execution_mode
from agent.vault import PrivateVault


class WithVault(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name) / "data"
        vault_module.set_encryption_key_override("working-copy-test-key")
        self.addCleanup(vault_module.set_encryption_key_override, None)
        self.vault = self.make()
        (self.data / "memory").mkdir()
        (self.data / "memory/recent_context.json").write_text("{}", encoding="utf-8")
        self.write("operator_channel.json", '{"said": "a secret\\n \u00e8"}\n')
        self.mood = self.data / "memory/agent_state.json"
        self.mood.write_text('{"emotions": {"warm": {"cause": "a secret he told"}}}', encoding="utf-8")
        self.vault.save_vault()

    def make(self):
        return PrivateVault(self.data / ".vault", self.data / "vault.enc")

    def write(self, name, text):
        (self.data / ".vault" / name).write_text(text, encoding="utf-8")

    def readable(self):
        return sorted(p.name for p in (self.data / ".vault").iterdir() if p.suffix != ".lock")

    def put_away(self, vault=None):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            done = (vault or self.vault).close()
        self.assertNotIn("secret", said.getvalue())
        return done


class TestPuttingAway(WithVault):
    def test_nothing_readable_is_left_and_the_next_start_has_all_of_it(self):
        self.write("memory_index.db", "derived")
        self.write("life.json.abc.tmp", "half a secret")
        self.write("life.json.lock", "0")
        before = (self.data / ".vault/operator_channel.json").read_text(encoding="utf-8")
        self.assertTrue(self.put_away())
        self.assertEqual(self.readable(), [])
        self.assertTrue((self.data / "memory/recent_context.json").exists())
        self.assertTrue(self.make().load_vault())
        self.assertEqual((self.data / ".vault/operator_channel.json").read_text(encoding="utf-8"), before)

    def test_her_feelings_and_their_private_causes_go_and_come_back_too(self):
        before = self.mood.read_text(encoding="utf-8")
        half = self.mood.with_name("agent_state.json.abc.tmp")
        for start in (lambda: self.vault, self.make):  # in the same process, and in the next one
            half.write_text("half a secret", encoding="utf-8")
            self.assertTrue(self.put_away())
            self.assertFalse(self.mood.exists() or half.exists())
            self.vault = start()
            self.assertTrue(self.vault.load_vault())
            self.assertEqual(self.mood.read_text(encoding="utf-8"), before)
            self.vault.save_vault()
            self.assertIn(before, self.vault._decrypt().values())

    def test_a_feeling_that_was_not_saved_is_never_removed(self):
        self.mood.write_text('{"emotions": {}}', encoding="utf-8")
        self.assertFalse(self.put_away())
        self.assertEqual(self.mood.read_text(encoding="utf-8"), '{"emotions": {}}')
        self.assertIn("operator_channel.json", self.readable())

    def test_the_encrypted_file_is_on_the_disk_before_it_replaces_the_old_one(self):
        steps, replace, fsync = [], os.replace, os.fsync
        self.write("life.json", "new")
        with patch("agent.vault.os.fsync", side_effect=lambda f: steps.append("on disk") or fsync(f)), \
             patch("agent.vault.os.replace", side_effect=lambda *a: steps.append("replaced") or replace(*a)):
            self.vault.save_vault()
        self.assertEqual(steps, ["on disk", "replaced"])

    def test_what_is_not_in_the_encrypted_file_is_never_removed(self):
        for name in ("operator_channel.json", "new.json"):
            with self.subTest(name):
                self.write(name, "a secret that was not saved")
                self.assertFalse(self.put_away())
                self.assertIn(name, self.readable())
                self.vault.save_vault()

    def test_it_stays_when_the_encrypted_file_is_missing_or_does_not_open(self):
        kept = self.readable()
        enc = self.data / "vault.enc"
        good = enc.read_bytes()
        enc.write_bytes(b"damaged")
        self.assertFalse(self.put_away())
        enc.unlink()
        self.assertFalse(self.put_away())
        self.assertEqual(self.readable(), kept)
        enc.write_bytes(good)
        vault_module.set_encryption_key_override("another key")
        self.assertFalse(self.put_away())
        self.assertEqual(self.readable(), kept)

    def test_a_memory_that_was_not_opened_is_never_written_over(self):
        self.put_away()
        before = (self.data / "vault.enc").read_bytes()
        for vault in (self.vault, self.make()):
            self.write("outbox.json", "{}")
            with self.assertRaises(RuntimeError):
                vault.save_vault()
            self.assertEqual((self.data / "vault.enc").read_bytes(), before)
        self.assertTrue(self.vault.load_vault())
        self.assertTrue(self.vault.save_vault())


class TestWhenTheProgramStops(WithVault):
    def setUp(self):
        super().setUp()
        for item in (patch("agent.vault.vault", self.vault), patch("agent.daemon.vault", self.vault), patch("agent.daemon.DATA_DIR", self.data),
                     patch.dict(os.environ, {"PERSONA_DATA_DIR": str(self.data), "PERSONA_GIT_CHECKPOINT": "0", "PERSONA_BACKUP_MINUTES": "0"})):
            item.start()
            self.addCleanup(item.stop)

    def live(self, *_args, **_kwargs):
        self.assertIn("operator_channel.json", self.readable())
        self.write("life.json", "a new secret")
        return 0

    def assert_all_is_kept(self):
        self.assertEqual(self.readable(), [])
        self.assertTrue(self.make().load_vault())
        self.assertEqual((self.data / ".vault/life.json").read_text(encoding="utf-8"), "a new secret")

    def test_after_a_single_run(self):
        with patch.object(sys, "argv", ["agent_runner.py"]), patch("agent.runner.main", side_effect=self.live), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(), 0)
        self.assert_all_is_kept()

    def start_daemon(self, run):
        with patch("agent.daemon.Daemon") as loop, patch("agent.daemon._problem", side_effect=lambda: self.vault.load_vault() and None), \
             execution_mode("live"), contextlib.redirect_stdout(io.StringIO()):
            loop.return_value.run.side_effect = run
            return daemon.main()

    def test_after_the_always_on_mode(self):
        self.assertEqual(self.start_daemon(lambda: self.live() or self.vault.save_vault() and 0), 0)
        self.assert_all_is_kept()

    def test_after_the_always_on_mode_broke_off_with_something_unsaved(self):
        def breaks():
            self.live()
            raise KeyError("broken")
        with self.assertRaises(KeyError):
            self.start_daemon(breaks)
        self.assertIn("life.json", self.readable())


if __name__ == "__main__":
    unittest.main()
