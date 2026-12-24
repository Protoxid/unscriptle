"""Old details are not handed back to her as if they were new; what she writes about stays her choice."""

import json
import pathlib
import tempfile
import unittest
from unittest.mock import Mock, patch

from agent.life import LifeJournal, fresh_threads


class TestStaleDetails(unittest.TestCase):
    def test_only_recent_notes_reach_her(self):
        threads = [{"id": "pilates", "about": "a", "notes": [
            "2026-12-10: cue cards by the kettle", "2026-12-16: first", "2026-12-22: second", "2026-12-23: third"]}]
        recent = lambda date: fresh_threads(threads, date)[0]["recent"]
        # Pre-NOTES_FROM scripted notes never enter, while post-NOTES_FROM notes stay within NOTE_DAYS
        # and the latest post-NOTES_FROM note is kept even past 7 days so ongoing threads aren't forgotten.
        self.assertEqual(recent("2026-12-15"), ["2026-12-16: first", "2026-12-22: second", "2026-12-23: third"])
        self.assertEqual(recent("2026-12-30"), ["2026-12-23: third"])
        self.assertEqual(fresh_threads(threads, "2026-12-23", limit=6)[0]["recent"], threads[0]["notes"][1:])
        self.assertEqual(recent("2027-02-01"), ["2026-12-23: third"])
        self.assertEqual(fresh_threads(threads, "")[0]["about"], "a")

    def test_old_notes_stay_stored_but_leave_the_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "life.json"
            path.write_text(json.dumps({"threads": [
                {"id": "pilates", "about": "x", "notes": ["2026-12-10: cue cards by the kettle"]}]}), encoding="utf-8")
            journal = LifeJournal(path)
            self.assertNotIn("kettle", json.dumps(journal.snapshot("2026-12-15")))
            self.assertIn("kettle", json.dumps(journal.load()))

    def test_private_chat_leaves_out_earlier_moments_he_heard(self):
        from agent.config import config
        from agent.generator import generator
        store = Mock()
        store.load.return_value = {"right_now": {}, "operator_chapters": [], "recent_stream": [
            {"activity": "reading cue cards while the kettle heats"}, {"activity": "walking along the river"}]}
        store.private_plans.return_value = []
        store.people.return_value = []
        with patch.object(config, "enable_wakeups", True), patch("agent.mind_state.mind_store", return_value=store):
            self.assertIn("kettle", generator._private_life_block())
            block = generator._private_life_block(["kettle on, cue cards out"])
        self.assertNotIn("kettle", block)
        self.assertIn("river", block)

    def test_no_prompt_or_persona_file_prescribes_or_bans_the_props(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        for path in (root / "agent").glob("*.py"):
            text = path.read_text(encoding="utf-8").lower()
            for prop in ("kettle", "cue card", "egg carton"):
                self.assertNotIn(prop, text, path.name)

    def test_pre_cutoff_world_and_log_stay_stored_but_leave_prompts(self):
        from agent.continuity import ContinuityStore
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            store = ContinuityStore(root / "continuity.json")
            data = store.load()
            data["world"] = {
                "activity": "boiling kettle", "belongings": ["cue cards"],
                "scope": "public", "updated_at": "2026-12-10T10:00:00+00:00",
            }
            store._save(data)
            self.assertNotIn("kettle", store.context(scope="public", subject="self"))
            self.assertIn("kettle", store.load()["world"]["activity"])

            data["world"]["updated_at"] = "2026-12-16T10:00:00+00:00"
            store._save(data)
            self.assertIn("kettle", store.context(scope="public", subject="self"))

            journal = LifeJournal(root / "life.json")
            journal.record("2026-12-14", "old kettle post", kind="post")
            with patch("agent.context_engine.home_now") as now:
                now.return_value.date.return_value = __import__("datetime").date(2026, 12, 16)
                journal.record("2026-12-16", "new coastal walk", kind="post")
                recent = [e["text"] for e in journal.recent_log(days=7)]
            self.assertEqual(recent, ["new coastal walk"])
            self.assertEqual(len(journal.load()["log"]), 2)


if __name__ == "__main__":
    unittest.main()
