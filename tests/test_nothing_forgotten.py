"""What she decided about her life, whom she already answered and which day it was do not get lost."""
import datetime as dt
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent.context_engine import build_environment_context
from agent.life import MAX_CHANGES_LOG, MAX_DETAILS, LifeJournal
from agent.memory_store import MemoryStore, memory_store


class LifeCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.journal = LifeJournal(self.root / "life.json")
        patcher = patch("agent.life.journal", lambda: self.journal)
        patcher.start()
        self.addCleanup(patcher.stop)

    def many_changes(self, count):
        for n in range(count):
            self.journal.change_life("2026-12-02", "favourite tea", f"tea number {n}")


class TestLifeFacts(LifeCase):
    def test_her_home_survives_any_number_of_later_changes(self):
        self.journal.change_life("2026-12-01", "home", "a flat by the sea in Busan")
        self.many_changes(MAX_CHANGES_LOG + 5)
        self.assertEqual(memory_store.get_identity()["residence"], "a flat by the sea in Busan")

    def test_a_removed_fact_stays_removed(self):
        self.journal.change_life("2026-12-01", "home", "a flat by the sea in Busan")
        self.journal.change_life("2026-12-01", "home", "", remove=True)
        self.many_changes(MAX_CHANGES_LOG + 5)
        self.assertEqual(memory_store.get_identity()["residence"], "")

    def test_the_change_log_still_has_a_limit(self):
        self.many_changes(MAX_CHANGES_LOG + 50)
        self.assertLessEqual(len(self.journal.changes()), MAX_CHANGES_LOG)


class TestLifeDetails(LifeCase):
    def fill(self, **how):
        self.journal.change_life("2026-12-01", "cat", "a grey cat named Miso", **how)
        for n in range(MAX_DETAILS + 3):
            self.journal.change_life("2026-12-02", f"small thing {n}", f"value {n}", **how)

    def test_an_old_detail_is_never_pushed_out(self):
        self.fill()
        self.assertEqual(self.journal.public_details()["cat"]["value"], "a grey cat named Miso")

    def test_an_old_private_detail_is_never_pushed_out(self):
        self.fill(private=True)
        self.assertEqual(self.journal.private_details()["cat"]["value"], "a grey cat named Miso")

    def test_a_prompt_gets_only_the_latest_ones(self):
        self.fill()
        self.assertEqual(len(self.journal.format_details()), MAX_DETAILS)
        self.assertEqual(len(self.journal.format_details(everything=True)), MAX_DETAILS + 4)

    def test_the_others_are_found_when_they_come_up(self):
        from agent.memory_index import life_rows
        self.fill()
        self.assertTrue(any("Miso" in row["text"] for row in life_rows(self.journal)))
        self.assertTrue(any("Miso" in json.dumps(row) for row in self.journal._recall_by_words("the cat", 6)))


class TestAlreadyAnswered(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = MemoryStore()
        self.store.recent_context_file = pathlib.Path(tmp.name) / "recent_context.json"

    def test_the_oldest_ids_are_forgotten_first(self):
        for n in range(320):
            self.store.mark_dm_handled(f"dm{n}")
            self.store.mark_notification_handled(f"n{n}", f"p{n}")
        kept = range(320 - 100, 320)
        self.assertTrue(all(self.store.has_replied_to_dm(f"dm{n}") for n in kept))
        self.assertTrue(all(self.store.has_replied_to_notification(f"n{n}") for n in kept))
        self.assertTrue(all(self.store.has_replied_to_post(f"p{n}") for n in kept))


class TestDiaryDay(unittest.TestCase):
    """She writes at night, or in the morning when she missed it: about the day that is over, not the one that began."""

    def diary(self, phase, *, force=False):
        import dataclasses
        from agent.consolidator import MemoryConsolidator
        from agent.state_manager import StateManager
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            journal = LifeJournal(root / "life.json")
            journal.add_moment("2026-12-20", "evening", "burned the soup", [])
            journal.add_moment("2026-12-21", "deep night", "lying awake", [])
            keeper = MemoryConsolidator(state_mgr=StateManager(root / "s.json"), mem_store=memory_store)
            keeper.journal_file = root / "diary.jsonl"
            context = dataclasses.replace(build_environment_context(), date_display="2026-12-21", circadian_phase=phase)
            with patch("agent.life.journal", lambda: journal), patch.object(keeper, "compact_memories"), \
                    patch("agent.continuity.reflect"), \
                    patch("agent.generator.generator._call_operator_llm", return_value=("the soup again.", "m")) as call:
                keeper.consolidate(context, dry_run=False, force=force)
            return json.loads(call.call_args.args[1]), keeper.read_recent_journal_entries()[-1]

    def test_the_nightly_diary_is_about_the_day_that_just_ended(self):
        asked, entry = self.diary("deep_night")
        self.assertEqual(asked["date"], "2026-12-20")
        self.assertIn("burned the soup", json.dumps(asked["your_day"]))
        self.assertEqual(entry["date"], "2026-12-20")

    def test_a_missed_night_is_written_up_in_the_morning_about_the_same_day(self):
        self.assertEqual(self.diary("morning")[0]["date"], "2026-12-20")

    def test_when_he_asks_for_it_in_the_evening_it_is_about_today(self):
        self.assertEqual(self.diary("evening", force=True)[0]["date"], "2026-12-21")


if __name__ == "__main__":
    unittest.main()
