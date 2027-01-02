"""A new persona starts with an empty memory exactly once, and only when somebody asks for it."""
import contextlib
import io
import os
import pathlib
import tempfile
import unittest
from unittest.mock import Mock, patch

from agent import daemon
from agent.runtime import execution_mode


class TestName(unittest.TestCase):
    def test_the_persona_goes_by_the_name_in_its_file_whatever_was_written_before(self):
        import json

        from agent.memory_store import CANON_IDENTITY, MemoryStore
        with tempfile.TemporaryDirectory() as folder:
            memory = pathlib.Path(folder)
            (memory / "identity_memory.json").write_text(json.dumps({**CANON_IDENTITY, "full_name": "Alex Example", "handle": "old.example"}))
            found = MemoryStore(memory).get_identity()
        self.assertEqual((found["full_name"], found["handle"]), (CANON_IDENTITY["full_name"], CANON_IDENTITY["handle"]))


class TestNewLife(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = pathlib.Path(folder.name) / "data"

    def vault(self):
        from agent.vault import PrivateVault
        return PrivateVault(self.data / ".vault", self.data / "vault.enc")

    def test_it_makes_an_encrypted_memory_that_opens_again(self):
        from agent.new_life import begin
        self.assertEqual(begin(self.vault()), "")
        self.assertNotIn(b"begun", (self.data / "vault.enc").read_bytes())
        self.assertTrue(self.vault().load_vault())
        self.assertEqual((self.data / ".state_base").read_text(), "")

    def test_it_never_touches_a_life_that_is_already_there(self):
        from agent.new_life import begin
        for trace in ("vault.enc", "vault.enc.bak", ".state_base", ".vault/life.json", "memory/recent_context.json"):
            with self.subTest(trace):
                path = self.data / trace
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("hers")
                self.assertIn(trace.split("/")[-1], begin(self.vault()))
                self.assertEqual(path.read_text(), "hers")
                path.unlink()

    def test_empty_starter_files_from_a_look_at_the_program_are_no_life(self):
        from agent.memory_store import MemoryStore
        from agent.new_life import begin
        MemoryStore(self.data / "memory")  # what every command does, "--help" included
        self.assertTrue(any((self.data / "memory").iterdir()))
        self.assertEqual(begin(self.vault()), "")
        self.assertTrue(self.vault().load_vault())

    def test_without_backups_a_new_life_starts_without_asking_github(self):
        from agent.new_life import begin
        vault = self.vault()
        begin(vault)
        with patch("agent.daemon.vault", vault), patch("agent.daemon.DATA_DIR", self.data), patch("agent.daemon.Daemon") as loop, \
             patch("agent.daemon.state_moved", Mock(return_value=None)) as moved, execution_mode("live"), \
             contextlib.redirect_stdout(io.StringIO()), patch.dict(os.environ, {"PERSONA_BACKUP_MINUTES": "0"}):
            loop.return_value.run.return_value = 0
            self.assertEqual(daemon.main(), 0)
            moved.assert_not_called()
            os.environ["PERSONA_BACKUP_MINUTES"] = "60"
            self.assertEqual(daemon.main(), 1)  # with backups on, another copy could have been running
            os.environ["PERSONA_BACKUP_MINUTES"] = "0"
            (self.data / ".state_base").write_text("abc")  # it has been backed up before
            self.assertEqual(daemon.main(), 1)


if __name__ == "__main__":
    unittest.main()
