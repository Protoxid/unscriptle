"""Regression tests for micro-level humanness improvements and privacy isolation."""
import datetime as dt
import json
import pathlib
import tempfile
import unittest
from unittest.mock import Mock, patch

from agent import holidays
from agent.consolidator import MemoryConsolidator
from agent.context_engine import WeatherSnapshot, build_environment_context, home_now
from agent.continuity import ContinuityStore, learn_interaction
from agent.discussion import casual_draft, grounded_draft
from agent import languages
from agent.generator import ContentGenerator
from agent.image_engine import ImageEngine, _load_visual_history, _record_visual_history
from agent.life import LifeJournal, _annotate_day_for_phase
from agent.memory_store import MemoryStore, UserProfile
from agent.public_boundary import BOUNDARY
from agent.runtime import execution_mode
from agent.state_manager import StateManager
from agent.validator import ContentValidator
from agent.vault import vault
from agent.voice import OWN_POST_VOICE, VOICE


class TestPromptAndLanguagePolish(unittest.TestCase):
    def test_voice_and_boundary_are_deduplicated_in_drafts(self):
        gen = ContentGenerator()
        ctx = build_environment_context()
        sys_prompt = gen._build_system_prompt(ctx)

        draft_gen = Mock()
        draft_gen._call_llm.side_effect = [
            (json.dumps({"text": "quiet afternoon.", "kind": "social", "claims": []}), "mock"),
            (json.dumps({"approved": True, "issue": "none"}), "mock"),
        ]
        with patch("agent.discussion.source_packet", return_value=[]), \
             patch("agent.discussion.ReferenceLibrary"), \
             patch("agent.validator.validator.validate_outgoing_text", return_value=(True, "quiet afternoon.", "")):
            grounded_draft(draft_gen, sys_prompt, "hi", content_type="reply", private=False)
        grounded_sys = draft_gen._call_llm.call_args_list[0].args[0]
        self.assertEqual(grounded_sys.count(VOICE), 1)
        self.assertEqual(grounded_sys.count(BOUNDARY), 1)

        casual_gen = Mock()
        casual_gen._call_llm.side_effect = [
            ("cold wind on the street", "mock"),
            (json.dumps({"approved": True, "issue": "none"}), "mock"),
        ]
        with patch("agent.validator.validator.validate_outgoing_text", return_value=(True, "cold wind on the street", "")):
            casual_draft(casual_gen, sys_prompt, "moment")
        casual_sys = casual_gen._call_llm.call_args_list[0].args[0]
        self.assertEqual(casual_sys.count(VOICE), 1)
        self.assertEqual(casual_sys.count(OWN_POST_VOICE), 1)
        self.assertEqual(casual_sys.count(BOUNDARY), 1)

    def test_temperature_forwarding_compatible_with_variadic_mocks(self):
        gen = ContentGenerator()
        seen = []

        def query(model, *args):
            seen.append((model, len(args), args[-1] if len(args) > 3 else None))
            return "ok"

        with execution_mode("live"), \
             patch("agent.generator.budget_manager.reserve", return_value="res_1"), \
             patch("agent.generator.budget_manager.mark_submitted"), \
             patch("agent.generator.budget_manager.reconcile"), \
             patch.object(gen, "_query_openrouter", side_effect=query):
            gen._call_llm("sys", "usr")
            gen._call_llm("sys", "usr", temperature=0.85)
        self.assertEqual(seen[0][1], 3)
        self.assertIsNone(seen[0][2])
        self.assertEqual(seen[1][1], 4)
        self.assertEqual(seen[1][2], 0.85)

    def test_main_language_and_punctuation_normalization(self):
        self.assertEqual(languages.of("just made 김밥 for dinner"), "en")
        self.assertEqual(languages.of("오늘 pilates 수업 갔다"), "ko")
        self.assertEqual(languages.of("안녕하세요"), "ko")

        ok, pub, _ = ContentValidator.validate_outgoing_text(
            "really?! nice!! see https://example.com/a!b", content_type="reply", check_repetition=False
        )
        self.assertTrue(ok)
        self.assertEqual(pub, "really?! nice!! see https://example.com/a!b")  # her punctuation is her own

        ok_op, priv, _ = ContentValidator.validate_outgoing_text(
            "wait really!!", content_type="operator", check_repetition=False
        )
        self.assertTrue(ok_op)
        self.assertEqual(priv, "wait really!!")

    def test_dashes_come_out_as_a_phone_keyboard_types_them(self):
        # Em and en dashes gave her away as a model, and so did " - " in their place (operator, 2026-12-22).
        cases = {
            "i was gonna call — then 대구 knocked the cup over": "i was gonna call, then 대구 knocked the cup over",
            "home now—finally": "home now, finally",
            "shift was 3–5 hours": "shift was 3-5 hours",
            "seongsu-dong, well-lit": "seongsu-dong, well-lit",
        }
        for kind in ("operator", "post", "reply"):
            for raw, typed in cases.items():
                with self.subTest(kind=kind, raw=raw):
                    ok, out, _ = ContentValidator.validate_outgoing_text(raw, content_type=kind, check_repetition=False)
                    self.assertTrue(ok)
                    self.assertEqual(out, typed)


class TestStateAndEmotionalContinuity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state_mgr = StateManager(pathlib.Path(self.tmp.name) / "state.json")

    def test_format_prompt_state_omits_percentages_and_hides_private_causes(self):
        self.state_mgr.record_feelings({"angry": 0.75}, "he teased me", scope="private")
        line = self.state_mgr.format_prompt_state()
        self.assertIn("angry", line)
        self.assertNotIn("teased", line)
        self.assertNotIn("%", line)
        self.assertNotIn("energy", line)

    def test_learn_interaction_appraises_feelings_only_for_public_scope(self):
        store = ContinuityStore(pathlib.Path(self.tmp.name) / "continuity.json")
        public_payload = json.dumps({
            "memories": [],
            "commitments": [],
            "feelings": {"feelings": {"happy": 0.6}, "because": "nice talk about indie film"},
        })
        private_payload = json.dumps({
            "memories": [],
            "commitments": [],
            "feelings": {"feelings": {"shy": 0.9}, "because": "private telegram secret"},
        })

        with execution_mode("live"), \
             patch("agent.continuity.ContinuityStore", return_value=store), \
             patch("agent.state_manager.state_manager", self.state_mgr), \
             patch("agent.generator.generator._call_llm", side_effect=[(public_payload, "m"), (private_payload, "m"), (private_payload, "m")]):
            learn_interaction("pub-1", "that film was great", "right, loved the ending", "alice", scope="public")
            learn_interaction("op-1", "secret operator chat", "private reply", "operator", scope="operator")
            learn_interaction("dm-1", "secret dm", "private dm reply", "did:plc:bob", scope="private:did:plc:bob")

        pub_text = self.state_mgr.feelings_text("public")
        self.assertIn("happy", pub_text)
        self.assertIn("indie film", pub_text)
        self.assertNotIn("shy", pub_text)
        self.assertNotIn("secret", pub_text)


class TestLifeJournalAndPrivateIsolation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.journal = LifeJournal(self.root / "life.json")

    def test_phase_annotation_does_not_mutate_stored_days_and_recent_log_uses_seoul(self):
        day = {"moments": [{"when": "morning", "what": "coffee"}, {"when": "evening", "what": "cooking"}], "mood": "calm"}
        annotated = _annotate_day_for_phase(day, "midday")
        self.assertEqual(annotated["moments"][0]["timing"], "earlier_or_now")
        self.assertEqual(annotated["moments"][1]["timing"], "later_today")
        self.assertNotIn("timing", day["moments"][0])

        seoul_yesterday = (dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date() - dt.timedelta(days=1)).isoformat()
        self.journal.record(seoul_yesterday, "stretched after class")
        self.assertEqual(len(self.journal.recent_log(days=2)), 1)

    def test_private_telegram_and_dm_read_life_journal_without_writing_to_it(self):
        today = home_now().date().isoformat()
        self.journal.record(today, "made roasted barley tea at home")
        ctx = build_environment_context()
        ctx.date_display = today
        ctx.circadian_phase = "evening"

        gen = ContentGenerator()
        with patch("agent.life.journal", return_value=self.journal), \
             patch("agent.continuity.ContinuityStore.context", return_value=""), \
             patch("agent.vault.vault.read_journal_entries", return_value=[{"date": "2026-12-14", "entry": "secret diary reflection"}]), \
             patch("agent.state_manager.state_manager.feelings_text", return_value="calm"):
            priv_sys = gen._build_private_system_prompt(ctx)
            pub_sys = gen._build_system_prompt(ctx)

        # Her Telegram prompt no longer lays out her day log or diary; her memory search brings them up when relevant.
        self.assertNotIn("made roasted barley tea at home", priv_sys)
        self.assertNotIn("secret diary reflection", priv_sys)
        self.assertNotIn("secret diary reflection", pub_sys)

        with patch("agent.life.journal", return_value=self.journal), \
             patch("agent.continuity.ContinuityStore.context", return_value=""), \
             patch("agent.discussion.grounded_draft", return_value=("hey", "mock")) as gd:
            gen.generate_dm_reply([{"sender_handle": "alice", "text": "how was today"}], UserProfile(handle="alice"), ctx)
        dm_user_prompt = gd.call_args.args[2]
        self.assertIn("made roasted barley tea at home", dm_user_prompt)
        self.assertNotIn("life", gd.call_args.kwargs)
        self.assertEqual(len(self.journal.load()["log"]), 1)

    def test_public_reply_records_to_life_journal_while_dm_does_not(self):
        import agent.runner as runner
        from agent.candidates import ActionType, DecisionOutcome

        ctx = build_environment_context()
        ctx.date_display = "2026-12-15"
        reply_outcome = DecisionOutcome(
            ActionType.REPLY_COMMENT,
            "reply",
            {"notification": {"uri": "at://u/post/1", "cid": "c1", "author": {"handle": "alice", "did": "did:plc:a"}}, "text": "hey"},
            "acknowledge",
        )
        with patch("agent.life.journal", return_value=self.journal), \
             patch.object(runner.memory_store, "has_replied_to_notification", return_value=False), \
             patch.object(runner.memory_store, "has_replied_to_post", return_value=False), \
             patch.object(runner.memory_store, "record_user_interaction"), \
             patch.object(runner.memory_store, "record_recent_reply"), \
             patch.object(runner.memory_store, "record_recent_like"), \
             patch.object(runner.memory_store, "clear_notification_attempt"), \
             patch.object(runner.bsky_client, "get_thread_context", return_value={}), \
             patch.object(runner.bsky_client, "can_reply_to_thread", return_value=(True, "OK")), \
             patch.object(runner.bsky_client, "publish_reply", return_value={"uri": "at://me/post/99"}), \
             patch.object(runner.bsky_client, "like_post", return_value={}), \
             patch.object(runner.bsky_client, "update_seen"), \
             patch.object(runner.generator, "generate_reply", return_value=("just finished practicing cues", "mock")), \
             patch("agent.continuity.learn_interaction"):
            runner._execute_reply_comment(reply_outcome, ctx, is_dry=False, auth_ok=True)
        self.assertEqual(len(self.journal.load()["log"]), 1)
        self.assertEqual(self.journal.load()["log"][0]["kind"], "reply")


class TestMemoryRetrievalAndConsolidator(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)

    def test_korean_ngram_retrieval_and_repetition_check(self):
        store = ContinuityStore(self.root / "continuity.json")
        src = store.observe("s1", "필라테스 리포머 연습이 힘들었다", kind="user_statement", scope="public", subject="self")
        store.apply("p1", {"memories": [{"id": "m1", "kind": "opinion", "text": "필라테스 리포머 연습이 힘들었다", "quote": "필라테스 리포머 연습이 힘들었다", "confidence": 0.9, "source_ids": [src]}]}, [src], scope="public", subject="self")
        ctx_json = store.context("필라테스를 좋아해", scope="public", subject="self", limit=1)
        self.assertIn("필라테스 리포머", ctx_json)

        mem = MemoryStore(memory_dir=self.root / "mem")
        mem.record_recent_post("성수동에서 아이스 아메리카노를 마셨다", topic="moment", post_id="p1")
        ok, _ = ContentValidator.check_post_repetition("성수동에서 아이스 아메리카노를 마셨다!", memory=mem)
        self.assertFalse(ok)

    def test_opinions_and_private_journal_continuity(self):
        mem = MemoryStore(memory_dir=self.root / "mem")
        pub_id = mem.format_identity_prompt(public_persona=True)
        priv_id = mem.format_identity_prompt(public_persona=False)
        self.assertIn("Ha Mira", pub_id)
        self.assertIn("Ha Mira", priv_id)

        state_mgr = StateManager(self.root / "state.json")
        cons = MemoryConsolidator(state_mgr=state_mgr, mem_store=mem)
        cons.journal_file = self.root / "private_journal.jsonl"
        cons._append_journal({"date": "2026-12-14", "entry": "missed the early bus"})
        with patch("agent.continuity.ContinuityStore.context", return_value="[]"), \
             patch("agent.continuity.reflect"), \
             patch("agent.generator.generator._call_llm", return_value=("slept better tonight", "mock")) as call:
            cons.consolidate(dry_run=False, force=True)
        self.assertTrue(any("missed the early bus" in str(c.args[0]) for c in call.call_args_list))


class TestVisualHistoryAndWeather(unittest.TestCase):

    def test_lunar_holidays_and_weather_summary_compatibility(self):
        self.assertIn("추석", holidays.on(dt.date(2026, 9, 25), "KR"))
        self.assertIn("설날", holidays.on(dt.date(2027, 2, 7), "KR"))
        self.assertIn("부처님 오신 날", holidays.on(dt.date(2026, 5, 24), "KR"))
        self.assertIn("개천절", holidays.on(dt.date(2028, 10, 3), "KR"))
        self.assertIn("추석", holidays.on(dt.date(2028, 10, 3), "KR"))

        plain = WeatherSnapshot(10.0, "clear sky", False, False, 5.0, "2026-12-15T00:00:00Z")
        self.assertEqual(plain.summary(), "10°C, clear sky")

        rich = WeatherSnapshot(
            2.0, "clear sky", False, False, 12.0, "2026-12-15T00:00:00Z",
            apparent_temperature_c=-3.0, temp_min_c=-2.0, temp_max_c=8.0, pm2_5=42.0, pm10=90.0
        )
        s = rich.summary()
        self.assertIn("feels like -3°C", s)
        self.assertIn("daily -2–8°C", s)
        self.assertIn("fine dust high", s)

        import agent.context_engine as ce
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = pathlib.Path(tmp) / "weather_cache.json"
            cache_file.write_text(json.dumps({
                "temperature_c": 11.0,
                "description": "clear sky",
                "is_raining": False,
                "is_snowing": False,
                "windspeed_kmh": 4.0,
                "retrieved_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "place": "seoul, south korea", "legacy_extra": "ignored",
            }), encoding="utf-8")
            with patch.object(ce, "WEATHER_CACHE_FILE", cache_file):
                snap = ce.fetch_weather(
                    "Seoul, South Korea",
                    location_info={"name": "Seoul", "country_code": "KR", "lat": 37.5665, "lon": 126.9780, "timezone": "Asia/Seoul"},
                )
            self.assertEqual(snap.temperature_c, 11.0)
            self.assertIsNone(snap.pm2_5)


if __name__ == "__main__":
    unittest.main()
