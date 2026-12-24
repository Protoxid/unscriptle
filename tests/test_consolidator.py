"""
tests/test_consolidator.py — Unit tests for Nightly Cognitive Memory Consolidation.
"""

import tempfile
import pathlib
import unittest
from unittest.mock import patch, MagicMock

from agent.consolidator import MemoryConsolidator
from agent.memory_store import memory_store
from agent.state_manager import state_manager


class TestConsolidator(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.journal_file = pathlib.Path(self.tmp_dir.name) / "private_journal.jsonl"
        self.orig_users_file = memory_store.users_file
        self.test_users_file = pathlib.Path(self.tmp_dir.name) / "user_memory.json"
        memory_store.users_file = self.test_users_file

        self.orig_state_file = state_manager.state_file
        self.test_state_file = pathlib.Path(self.tmp_dir.name) / "agent_state.json"
        state_manager.state_file = self.test_state_file

        self.consolidator = MemoryConsolidator(
            state_mgr=state_manager,
            mem_store=memory_store,
        )
        self.consolidator.journal_file = self.journal_file

    def tearDown(self):
        memory_store.users_file = self.orig_users_file
        state_manager.state_file = self.orig_state_file
        self.tmp_dir.cleanup()

    def test_read_empty_journal(self):
        entries = self.consolidator.read_recent_journal_entries()
        self.assertEqual(entries, [])

    def test_journal_appending(self):
        entry = {"date": "2026-10-06", "entry": "autumn air was brisk on line 2."}
        self.consolidator._append_journal(entry)
        entries = self.consolidator.read_recent_journal_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["entry"], "autumn air was brisk on line 2.")

    def test_consolidation_writes_the_journal_and_marks_the_day(self):
        with patch("agent.generator.generator._call_llm", return_value=("quiet evening at home.", "mock")):
            res = self.consolidator.consolidate(dry_run=False, force=True)
        self.assertEqual(res["status"], "success")
        self.assertNotIn("relationships_evolved", res)
        self.assertEqual(state_manager.get_state().last_consolidation_date, res["date"])
        self.assertGreaterEqual(len(self.consolidator.read_recent_journal_entries()), 1)

    def test_nightly_diary_uses_chat_turns_and_operator_validator(self):
        from agent.generator import SPONTANEOUS_INBOUND_MARKER
        hist = [{"when": "1 hour ago", "inbound": SPONTANEOUS_INBOUND_MARKER, "reply": "rain all afternoon"}]
        diary_text = "line one about today\nline two before bed."
        with patch("agent.operator_channel.OperatorChannel.history", return_value=hist), \
             patch("agent.generator.generator._call_operator_llm", return_value=(diary_text, "mock")) as call:
            res = self.consolidator.consolidate(dry_run=False, force=True)
        self.assertEqual(res["status"], "success")
        self.assertTrue(call.call_args.kwargs.get("chat"))
        self.assertNotIn(SPONTANEOUS_INBOUND_MARKER, call.call_args.args[1])
        # Operator validator preserves single line breaks instead of Bluesky DM double-newline flattening.
        self.assertEqual(self.consolidator.read_recent_journal_entries()[-1]["entry"], diary_text)


if __name__ == "__main__":
    unittest.main()
