"""Failures that are safe to skip still leave one line in the log, with the kind of error only, never her words."""

import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent.consolidator import MemoryConsolidator
from agent.memory_store import memory_store
from agent.state_manager import state_manager
from agent.vault import PrivateVault

SECRET = "a secret line of her diary"


def diary(path: pathlib.Path) -> None:
    path.write_text("\n".join([
        json.dumps({"date": "2026-12-19", "entry": "first"}),
        '{"date": "2026-12-20", "entry": "' + SECRET + ' cut off',
        json.dumps({"date": "2026-12-21", "entry": "after the damaged line"}),
    ]) + "\n", encoding="utf-8")


def logged(call):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = call()
    return result, out.getvalue()


class TestOneDamagedDiaryLine(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def test_her_private_diary_keeps_the_entries_after_it(self):
        vault = PrivateVault(vault_dir=self.dir / ".vault", enc_file=self.dir / "vault.enc")
        diary(self.dir / ".vault" / "private_journal.jsonl")
        entries, log = logged(lambda: vault.read_journal_entries(limit=10))
        self.assertEqual([e["entry"] for e in entries], ["first", "after the damaged line"])
        self.assertIn("1 unreadable", log)
        self.assertNotIn(SECRET, log)

    def test_a_plain_journal_file_keeps_them_too(self):
        consolidator = MemoryConsolidator(state_mgr=state_manager, mem_store=memory_store)
        consolidator.journal_file = self.dir / "journal.jsonl"
        diary(consolidator.journal_file)
        entries, log = logged(lambda: consolidator.read_recent_journal_entries(limit=10))
        self.assertEqual([e["entry"] for e in entries], ["first", "after the damaged line"])
        self.assertIn("1 unreadable", log)
        self.assertNotIn(SECRET, log)


class TestSkippedWritesAreLogged(unittest.TestCase):
    def test_a_lost_telegram_position_is_logged_without_its_contents(self):
        with patch("agent.memory_store.write_json", side_effect=OSError(SECRET)), \
             patch.object(memory_store, "get_recent_context", return_value={}):
            _, log = logged(lambda: memory_store.set_telegram_last_update_id(42))
        self.assertIn("OSError", log)
        self.assertNotIn(SECRET, log)


if __name__ == "__main__":
    unittest.main()
