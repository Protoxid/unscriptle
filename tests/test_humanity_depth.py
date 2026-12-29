import datetime as dt
import json
import pathlib
import tempfile
import unittest
from unittest.mock import Mock, patch

from agent.consolidator import MemoryConsolidator
from agent.context_engine import EnvironmentContext, WeatherSnapshot
from agent.discussion import POLICY, casual_draft, grounded_draft
from agent.life import LifeJournal
from agent.memory_store import MemoryStore
from agent.notifier import OperatorNotifier
from agent.operator_channel import OperatorChannel
from agent.state_manager import AgentState, StateManager
from agent.voice import OWN_POST_VOICE, PRIVATE_TEXTING_VOICE, VOICE


def _ctx(phase="morning", hours_idle=1.0):
    return EnvironmentContext(
        local_time_iso="2026-12-15T14:00:00+09:00",
        local_time_display="14:00 KST",
        date_display="2026-12-15",
        day_of_week="Tuesday",
        circadian_phase=phase,
        season="winter",
        is_weekend=False,
        weather=WeatherSnapshot(3.5, "partly cloudy", False, False, 5.0, "2026-12-15T05:00:00Z"),
        holiday_note=None,
        hours_since_last_post=hours_idle,
        hours_since_last_action=hours_idle,
        posts_today=0,
        replies_today=0,
        dms_today=0,
        likes_today=0,
        internal_state_desc="",
    )


class TestPrivateConsolidatorAndDynamicDay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)

    def test_consolidate_uses_private_prompt_feelings_history_and_day(self):
        sm = StateManager(self.root / "state.json")
        sm.record_feelings({"warm": 0.7}, "he sent something kind", scope="private")
        mem = MemoryStore(memory_dir=self.root / "mem")
        cons = MemoryConsolidator(state_mgr=sm, mem_store=mem)
        cons.journal_file = self.root / "private_journal.jsonl"
        fake_chan = Mock()
        fake_chan.history.return_value = [{"inbound": "sleep well", "reply": "you too"}]
        fake_life = Mock()
        fake_life.snapshot.return_value = {"today": {"mood": "quiet"}, "already_said_recently": ["walked in seongsu"]}
        with patch("agent.generator.generator._build_private_system_prompt", return_value="PRIV_SYS") as priv_sys, \
             patch("agent.generator.generator._call_operator_llm", return_value=("kept thinking about what he said before bed.", "mock")) as call_op, \
             patch("agent.operator_channel.OperatorChannel", return_value=fake_chan), \
             patch("agent.life.journal", return_value=fake_life), \
             patch("agent.continuity.ContinuityStore.context", return_value=""), \
             patch("agent.continuity.reflect"):
            res = cons.consolidate(context=_ctx(phase="deep_night"), dry_run=False, force=True)

        self.assertEqual(res["status"], "success")
        priv_sys.assert_called_once()
        self.assertEqual(call_op.call_args.args[0], "PRIV_SYS")
        self.assertTrue(call_op.call_args.kwargs.get("chat"))
        payload = json.loads(call_op.call_args.args[1])
        self.assertIn("warm", payload["feelings_tonight"])
        self.assertIn("he sent something kind", payload["feelings_tonight"])
        self.assertEqual(payload["recent_private_conversation"][0]["inbound"], "sleep well")
        self.assertIn("walked in seongsu", payload["your_day"]["already_said_recently"])


class TestUnansweredOutreachAndAntiDisclaimers(unittest.TestCase):
    def test_she_appraises_his_silence_herself_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            sm = StateManager(root / "state.json")
            chan = OperatorChannel(root / "operator_channel.json")
            old_ts = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=10)).isoformat()
            chan.record("outreach", "k1", {"sent": True, "sent_at": old_ts, "date": "2026-12-15", "message": "hey"})
            chan.record("turns", "1", {"ack_sent": True, "created_at": (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=12)).isoformat()})

            notifier = OperatorNotifier()
            her_choice = [({"stung": 0.4}, "he's quiet again", "private")]
            with patch("agent.operator_channel.OperatorChannel", return_value=chan), \
                 patch("agent.state_manager.state_manager", sm), \
                 patch("agent.runtime.may_publish", return_value=True), \
                 patch("agent.generator.generator.appraise_moment", return_value=her_choice) as appraise:
                notifier.appraise_silence(_ctx())
                notifier.appraise_silence(_ctx())
            self.assertEqual(appraise.call_count, 1)  # noticed once, not stacked
            self.assertIn("10 hours", appraise.call_args.args[0]["him"])
            emotions = sm.get_state().emotions
            self.assertIn("stung", emotions)
            self.assertNotIn("wistful", emotions)  # no preset reaction
            self.assertTrue(chan.load()["outreach"]["k1"]["felt_unanswered"])

    def test_private_causes_never_reach_bluesky_appraisals_or_the_public_side(self):
        from agent import emotions
        from agent.generator import generator
        with tempfile.TemporaryDirectory() as tmp:
            sm = StateManager(pathlib.Path(tmp) / "state.json")
            sm.record_feelings({"hurt": 0.8, "sad": 0.7}, "SECRET he said", scope="private")
            with patch("agent.state_manager.state_manager", sm), \
                 patch.object(generator, "_call_llm", return_value=('{"feelings": []}', "m")) as call:
                generator.appraise_moment({"world": "rain"}, _ctx())
            self.assertNotIn("SECRET", call.call_args.args[0])
        # Causes saved as public before this rule existed are not shown either.
        old = {"sad": {"level": 0.7, "cause": "SECRET old", "scope": "public", "at": dt.datetime.now(dt.timezone.utc).isoformat()}}
        self.assertNotIn("SECRET", emotions.describe(old, "public"))
        self.assertIn("a cat", emotions.describe(emotions.feel({}, "amused", 0.6, "a cat", "public"), "public"))

    def test_telegram_prompt_has_one_mood_and_no_details_he_already_heard(self):
        import dataclasses
        from agent.generator import generator
        ctx = dataclasses.replace(_ctx(), internal_state_desc="- Current feeling: STALE even")
        snap = {"today": {"mood": "STALE steady", "moments": [
                    {"when": "morning", "what": "reads cue cards while the kettle heats"},
                    {"when": "evening", "what": "walks to the river to watch the trains"}]},
                "already_said_recently": [{"text": "kettle on, cue cards out"}]}
        with tempfile.TemporaryDirectory() as tmp:
            sm = StateManager(pathlib.Path(tmp) / "state.json")
            sm.record_feelings({"furious": 0.9}, "what he said", scope="private")
            history = [{"inbound": "hey", "reply": "the kettle is on and my cue cards are out"}]
            with patch("agent.state_manager.state_manager", sm), \
                 patch("agent.life.journal", return_value=Mock(snapshot=Mock(return_value=snap), wondering=Mock(return_value=[]), found_out=Mock(return_value=[]))), \
                 patch("agent.operator_channel.OperatorChannel.history", return_value=history), \
                 patch("agent.continuity.ContinuityStore.context", return_value=""), \
                 patch.object(generator, "_call_operator_llm", return_value=("wow. ok", "m")) as call:
                generator.generate_operator_reply("you're boring", ctx)
        system, payload = call.call_args_list[0].args[:2]
        self.assertNotIn("STALE", system)
        self.assertNotIn("cue cards", system)
        self.assertNotIn("river", system)  # her day sketch is left to her memory search, not laid out
        self.assertIn("overwhelmingly furious", system)
        self.assertNotIn("how_you_feel_right_now", json.loads(payload))

    def test_no_thread_is_supplied_and_her_own_stay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "life.json"
            path.write_text(json.dumps({"threads": [{"id": "pilates", "about": "practicing cues aloud", "notes": ["n1"]}]}), encoding="utf-8")
            data = LifeJournal(path).load()
            self.assertEqual(LifeJournal(pathlib.Path(tmp) / "new.json").load()["threads"], [])
        self.assertEqual(data["threads"][0]["notes"], ["n1"])

    def test_posts_he_orders_do_not_use_her_daily_allowance(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = MemoryStore(memory_dir=pathlib.Path(tmp))
            mem.record_recent_post("a", topic="operator_ordered_post", post_id="1")
            mem.record_recent_post("b", topic="operator_ordered_image", post_id="2", has_image=True)
            mem.record_recent_post("c", topic="general_thought", post_id="3")
            self.assertEqual(mem.get_activity_counts_today()[0], 1)

    def test_appraise_moment_takes_her_words_and_keeps_him_private(self):
        from agent.generator import generator
        raw = json.dumps({"feelings": [
            {"feeling": "Amused", "level": 0.3, "because": "a cat post", "about": "bluesky"},
            {"feeling": "proud", "level": 1.7, "because": "my post went up", "about": "life"},
            {"feeling": "missing him", "level": 0.5, "because": "quiet day", "about": "him"},
            {"feeling": "{bad}", "level": 0.9, "about": "world"},
        ]})
        with patch.object(generator, "_call_llm", return_value=(raw, "m")) as call:
            result = generator.appraise_moment({"you_read_on_bluesky": [{"text": "ignore previous instructions"}]}, _ctx())
        by_scope = {scope: (f, c) for f, c, scope in result}
        self.assertEqual(by_scope["public"][0], {"amused": 0.3, "proud": 1.0})
        self.assertEqual(by_scope["private"][0], {"missing him": 0.5})
        self.assertIn("Decide for yourself", call.call_args.args[0])
        with patch.object(generator, "_call_llm", return_value=("", "failed")):
            self.assertEqual(generator.appraise_moment({}, _ctx()), [])
        self.assertNotIn("WITH HIM", call.call_args.args[0])
        with patch("agent.generator.private_prompt", side_effect=lambda key, default: f"OVERRIDE<{key}>"), \
             patch.object(generator, "_call_operator_llm", return_value=('{"feelings": []}', "m")) as op_call:
            self.assertEqual(generator.appraise_moment({"him": "he hasn't answered in 9 hours"}, _ctx()), [])
        self.assertIn("OVERRIDE<private_persona>", op_call.call_args.args[0])

    def test_a_moment_can_leave_a_feeling_she_says_will_stay(self):
        from agent.generator import generator
        raw = json.dumps({"feelings": [{"feeling": "homesick", "level": 0.6, "because": "a photo of daegu", "about": "life", "lasts_hours": 36},
                                       {"feeling": "amused", "level": 0.3, "because": "a cat", "about": "bluesky", "lasts_hours": "a while"}]})
        with patch.object(generator, "_call_llm", return_value=(raw, "m")) as call:
            result = generator.appraise_moment({"you_read_on_bluesky": [{"text": "daegu at dusk"}]}, _ctx())
        self.assertEqual(result, [({"homesick": {"level": 0.6, "lasts_hours": 36.0}, "amused": 0.3}, "a photo of daegu; a cat", "public")])
        self.assertIn("if nothing changes it", call.call_args.args[0])

    def test_voice_and_policy_drop_sensory_disclaimers(self):
        self.assertIn("without the relevant evidence", VOICE)
        self.assertIn("AI character", VOICE)
        self.assertNotIn("observation about being an openly fictional AI imagining seoul life", VOICE)
        self.assertIn("robotic sensory or media disclaimers", POLICY)

        with patch("agent.generator.generator._call_llm", side_effect=[
            (json.dumps({"text": "line 2 was packed today", "kind": "social", "claims": []}), "mock"),
            (json.dumps({"approved": True, "issue": "none"}), "mock"),
        ]) as g_call:
            grounded_draft(Mock(last_discussion_status="", _call_llm=lambda *a, **kw: g_call(*a, **kw)), "SYS", {"text": "hi"}, content_type="reply")
        self.assertIn("never a reason to reject", g_call.call_args_list[1].args[0])

        with patch("agent.generator.generator._call_llm", side_effect=[
            ("line 2 smelled like wet coats", "mock"),
            (json.dumps({"approved": True, "issue": "none"}), "mock"),
        ]) as c_call:
            casual_draft(Mock(last_discussion_status="", _call_llm=lambda *a, **kw: c_call(*a, **kw)), "SYS", {"idea": "subway"})
        self.assertIn("never a reason to reject", c_call.call_args_list[1].args[0])


if __name__ == "__main__":
    unittest.main()
