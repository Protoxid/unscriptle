"""Forgetting since a moment: what happened with him from then on goes, everything before it stays."""
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

from agent import forget
from agent.continuity import ContinuityStore
from agent.mind_state import MindStateStore
from agent.operator_channel import OperatorChannel
from agent.state_manager import StateManager

CUT = dt.datetime(2026, 12, 21, 15, 22, tzinfo=dt.timezone.utc)
BEFORE = "2026-12-21T15:21:00+00:00"
AFTER = "2026-12-21T15:30:00+00:00"


class ForgetSinceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_chat_after_the_moment_is_forgotten_and_the_play_before_it_stays(self):
        channel = OperatorChannel(self.dir / "operator_channel.json", persist=lambda: None)
        done = {"stage": "done", "ack_sent": True}
        channel.update("1", inbound="play", reply="playing", created_at=BEFORE, **done)
        channel.update("2", inbound="the line", reply="stop", created_at=AFTER, **done)
        channel.update("3", inbound="hey", reply="", created_at=AFTER, left_unanswered=True, **done)
        channel.update("4", inbound="unsent", reply="draft", created_at=AFTER, stage="prepared")
        data = channel.load()
        data["him_now"] = {"sense": "after", "at": AFTER}
        data["outreach"] = {"a": {"message": "before", "sent_at": BEFORE}, "b": {"message": "after", "sent_at": AFTER}}
        (self.dir / "operator_channel.json").write_text(json.dumps(data), encoding="utf-8")

        counts = forget.chat(channel, CUT)

        turns = channel.load()["turns"]
        self.assertEqual((turns["1"]["inbound"], turns["1"]["reply"]), ("play", "playing"))
        self.assertTrue(turns["2"]["forgotten"] and not turns["2"]["inbound"] and not turns["2"]["reply"])
        self.assertNotIn("left_unanswered", turns["3"])
        self.assertEqual(turns["4"]["reply"], "draft")  # an unsent answer is left for its own handling
        self.assertEqual([h["inbound"] for h in channel.history()], ["play"])
        self.assertNotIn("him_now", channel.load())
        self.assertEqual({k: v["message"] for k, v in channel.load()["outreach"].items()}, {"a": "before", "b": ""})
        self.assertEqual(counts, {"forgotten_messages": 2, "forgotten_own_messages": 1, "kept_unfinished": 1})

    def test_memories_of_him_since_the_moment_go_and_nothing_else(self):
        store = ContinuityStore(self.dir / "continuity.json")
        data = store.load()
        data["memories"] = {"old": {"scope": "operator", "updated_at": BEFORE}, "new": {"scope": "operator", "updated_at": AFTER},
                            "public": {"scope": "public", "updated_at": AFTER}}
        data["events"] = {"e1": {"scope": "operator", "occurred_at": AFTER}, "e2": {"scope": "operator", "occurred_at": BEFORE}}
        data["commitments"] = {"c": {"scope": "operator", "updated_at": AFTER}}
        (self.dir / "continuity.json").write_text(json.dumps(data), encoding="utf-8")

        counts = forget.memories(store, CUT)

        data = store.load()
        self.assertEqual(set(data["memories"]), {"old", "public"})
        self.assertEqual(set(data["events"]), {"e2"})
        self.assertEqual(data["commitments"], {})
        self.assertEqual(counts, {"memories": 1, "events": 1, "commitments": 1})

    def test_feelings_she_got_since_the_moment_go(self):
        manager = StateManager(self.dir / "agent_state.json")
        state = manager.get_state()
        state.emotions = {"calm": {"level": 0.4, "at": BEFORE, "scope": "public"}, "hurt": {"level": 0.9, "at": AFTER, "scope": "private"}}
        manager.save_state(state)

        self.assertEqual(forget.feelings(StateManager(self.dir / "agent_state.json"), CUT), 1)

        self.assertEqual(set(StateManager(self.dir / "agent_state.json").get_state().emotions), {"calm"})

    def test_her_moments_since_go_and_right_now_goes_back_to_the_last_one_before(self):
        store = MindStateStore(self.dir / "mind_state.json")
        store._change(lambda d: d.update(recent_stream=[
            {"at": BEFORE, "location": "her flat", "activity": "texting him", "thought": "fun", "private": True},
            {"at": AFTER, "location": "bed", "activity": "crying", "thought": "hurt"}],
            right_now={"location": "bed", "activity": "crying", "inner_thought": "hurt", "updated_at": AFTER}, stream_since_compact=2))

        self.assertEqual(forget.moments(store, CUT), 1)

        data = store.load()
        self.assertEqual([m["activity"] for m in data["recent_stream"]], ["texting him"])
        self.assertEqual(data["stream_since_compact"], 1)
        self.assertEqual((data["right_now"]["activity"], data["right_now"]["inner_thought"], data["right_now"]["private"]),
                         ("texting him", "fun", True))

    def test_diary_lines_since_go_and_undated_old_lines_are_placed_by_their_neighbours(self):
        path = self.dir / "private_journal.jsonl"
        rows = [{"entry": "old note"}, {"entry": "reflection", "timestamp": BEFORE}, {"entry": "unplaced note"},
                {"entry": "after reflection", "timestamp": AFTER}, {"entry": "late note"}, {"entry": "new note", "at": AFTER}]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")

        counts = forget.diary(path, CUT)

        kept = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(kept[:3], [json.dumps(r) for r in rows[:3]])
        self.assertEqual(kept[3:], ["not json"])  # a damaged line is kept as it is
        self.assertEqual(counts, {"forgotten_diary_lines": 3, "unplaced_diary_lines": 1})

    def test_a_feeling_from_before_stays_after_a_new_one_restamps_it_by_fading(self):
        from agent.emotions import apply_appraisal
        morning = dt.datetime(2026, 12, 21, 9, 0, tzinfo=dt.timezone.utc)
        tonight = dt.datetime(2026, 12, 21, 16, 0, tzinfo=dt.timezone.utc)
        emotions = apply_appraisal({}, {"calm": {"level": 0.9, "lasts_hours": 48}}, "a slow morning", "public", now=morning)
        emotions = apply_appraisal(emotions, {"hurt": 0.8}, "the line", "private", now=tonight)
        self.assertEqual(emotions["calm"]["at"], tonight.isoformat())  # fading moved it; when she felt it did not
        manager = StateManager(self.dir / "agent_state.json")
        state = manager.get_state()
        state.emotions = emotions
        manager.save_state(state)

        self.assertEqual(forget.feelings(StateManager(self.dir / "agent_state.json"), CUT), 1)

        self.assertEqual(set(StateManager(self.dir / "agent_state.json").get_state().emotions), {"calm"})

    def test_an_older_promise_touched_since_stays_without_the_later_source(self):
        store = ContinuityStore(self.dir / "continuity.json")
        data = store.load()
        data["events"] = {"e_old": {"scope": "operator", "occurred_at": BEFORE}, "e_new": {"scope": "operator", "occurred_at": AFTER}}
        data["commitments"] = {"week": {"scope": "operator", "updated_at": AFTER, "source_ids": ["e_old", "e_new"]},
                               "tonight": {"scope": "operator", "updated_at": AFTER, "source_ids": ["e_new"]}}
        (self.dir / "continuity.json").write_text(json.dumps(data), encoding="utf-8")

        counts = forget.memories(store, CUT)

        data = store.load()
        self.assertEqual(set(data["commitments"]), {"week"})
        self.assertEqual(data["commitments"]["week"]["source_ids"], ["e_old"])
        self.assertEqual(counts, {"events": 1, "commitments": 1, "kept_older": 1})

    def test_a_name_he_gave_in_a_forgotten_message_stays_known_to_the_privacy_check(self):
        channel = OperatorChannel(self.dir / "operator_channel.json", persist=lambda: None)
        channel.update("1", inbound="my name is Minjun", reply="hi", created_at=AFTER, stage="done", ack_sent=True)

        forget.chat(channel, CUT)

        self.assertIn("minjun", channel.load()["his_names"])  # privacy_guard reads his names from here

    def test_her_life_journal_since_goes_and_her_life_choices_stay(self):
        from unittest.mock import patch
        from agent import life as life_module
        journal = life_module.LifeJournal(self.dir / "life.json")
        with patch.object(life_module, "_utc_now", return_value=BEFORE):
            journal.add_moment("2026-12-21", "afternoon", "texting him", [{"id": None, "about": "learning guitar", "note": "first chord"}])
        with patch.object(life_module, "_utc_now", return_value=AFTER):
            journal.add_moment("2026-12-21", "evening", "crying in bed", [
                {"id": "learning_guitar", "note": "could not play"}, {"id": None, "about": "a hard night", "note": "alone"}])
            journal.add_moment("2026-12-21", "night", "", [{"id": "learning_guitar", "over": True}])
        data = journal.load()
        data["details"] = {"home": {"now": "a small flat"}}
        (self.dir / "life.json").write_text(json.dumps(data), encoding="utf-8")

        counts = forget.life(journal, CUT)

        data = journal.load()
        self.assertEqual([m["what"] for m in data["days"]["2026-12-21"]["moments"]], ["texting him"])
        self.assertEqual([(t["id"], t["notes"]) for t in data["threads"]], [("learning_guitar", ["2026-12-21: first chord"])])
        self.assertEqual(data["details"], {"home": {"now": "a small flat"}})
        self.assertEqual(counts, {"forgotten_life_moments": 1, "forgotten_thread_changes": 4})
        self.assertTrue(all("at" not in m for m in journal.snapshot("2026-12-21")["today"]["moments"]))  # not clock times

    def test_summaries_written_since_go(self):
        from unittest.mock import patch
        from agent import mind_state
        store = MindStateStore(self.dir / "mind_state.json")
        with patch.object(mind_state, "_now", return_value=dt.datetime(2026, 12, 21, 15, 0, tzinfo=dt.timezone.utc)):
            store.add_chapter("operator", "old week", "before")
        with patch.object(mind_state, "_now", return_value=dt.datetime(2026, 12, 21, 16, 0, tzinfo=dt.timezone.utc)):
            store.add_chapter("operator", "this week", "tonight")
            store.add_chapter("public", "this week", "tonight")
        store._change(lambda d: d["operator_chapters"].insert(0, {"period": "legacy", "summary": "no time"}))

        self.assertEqual(forget.chapters(store, CUT), 2)

        self.assertEqual([c["period"] for c in store.load()["operator_chapters"]], ["legacy", "old week"])
        self.assertEqual(store.load()["public_chapters"], [])

    def test_his_waiting_messages_since_go_including_ones_she_put_off(self):
        queue_file = self.dir / "telegram_inbox.json"
        stamp = lambda iso: int(dt.datetime.fromisoformat(iso).timestamp())
        queue_file.write_text(json.dumps({
            "1": {"text": "before", "date": stamp(BEFORE)}, "2": {"text": "after", "date": stamp(AFTER)},
            "3": {"text": "put off", "first_read_at": AFTER, "heard": "put off"}, "4": {"text": "no date"}}), encoding="utf-8")

        self.assertEqual(forget.waiting(queue_file, CUT), 2)

        self.assertEqual(set(json.loads(queue_file.read_text(encoding="utf-8"))), {"1", "4"})


if __name__ == "__main__":
    unittest.main()
